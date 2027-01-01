package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTestErrMsg(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"string error", `{"success":false,"error":"模型不存在"}`, "模型不存在"},
		{"object error", `{"error":{"message":"x"}}`, "x"},
		{"invalid JSON", `{`, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := testErrMsg([]byte(c.body)); got != c.want {
				t.Errorf("testErrMsg(%q) = %q, want %q", c.body, got, c.want)
			}
		})
	}
}

func TestTestErrMsgTruncatesTo200(t *testing.T) {
	long := strings.Repeat("界", 250) // 250 runes
	if got := testErrMsg([]byte(`{"success":false,"error":"` + long + `"}`)); len([]rune(got)) != 200 {
		t.Errorf("testErrMsg did not truncate to 200 runes, got %d", len([]rune(got)))
	}
}

func TestClassifyModelTest(t *testing.T) {
	cases := []struct {
		name          string
		body          string
		want          outcome
		wantCountable bool
	}{
		{"success", `{"success":true}`, outOK, true},
		{"unknown model", `{"success":false,"reason":"no_key","error":"模型不存在"}`, outDead, false},
		{"no config", `{"success":false,"error":"The model does not have config"}`, outDead, true},
		{"not allowed", `{"success":false,"error":"model is not allowed to access resource"}`, outDead, true},
		{"not found for account", `{"success":false,"error":"API key not found for account"}`, outDead, true},
		{"decision endpoint", `{"success":false,"error":"please use the decision endpoint"}`, outDead, true},
		{"free training", `{"success":false,"error":"free model training not available"}`, outDead, true},
		{"rate limit", `{"success":false,"reason":"rate_limited","error":"quota exceeded"}`, outRetry, false},
		{"paused", `{"success":false,"reason":"paused","error":"transient"}`, outRetry, false},
		{"malformed", `{`, outRetry, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, countable := classifyModelTest([]byte(c.body))
			if got != c.want || countable != c.wantCountable {
				t.Errorf("classifyModelTest(%q) = (%v,%v), want (%v,%v)", c.body, got, countable, c.want, c.wantCountable)
			}
		})
	}
}

func TestClassifyToolProbe(t *testing.T) {
	okBody := `{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"id":"1","function":{"name":"edit"}}]}}]}`
	readBody := `{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"id":"1","function":{"name":"read"}}]}}]}`
	noToolsBody := `{"choices":[{"finish_reason":"stop","message":{}}]}`
	lengthBody := `{"choices":[{"finish_reason":"length","message":{}}]}`
	toolErr := `{"error":{"message":"you must supply a tool for this request"}}`
	nonToolErr := `{"error":{"message":"upstream unavailable"}}`
	cases := []struct {
		name          string
		status        int
		body          string
		routed        string
		want          string
		outcome       outcome
		wantCountable bool
	}{
		{"200 edit tool ok", 200, okBody, "openrouter/a:free", "openrouter/a:free", outOK, false},
		{"200 read tool ok", 200, readBody, "openrouter/a:free", "openrouter/a:free", outOK, false},
		{"200 plain text -> no_tools", 200, noToolsBody, "openrouter/a:free", "openrouter/a:free", outNoTools, false},
		{"200 length -> retry", 200, lengthBody, "openrouter/a:free", "openrouter/a:free", outRetry, false},
		{"200 route mismatch -> retry (not countable)", 200, okBody, "google/x", "openrouter/a:free", outRetry, false},
		{"400 tool error -> no_tools", 400, toolErr, "google/x", "google/x", outNoTools, false},
		{"400 non-tool -> retry", 400, nonToolErr, "google/x", "google/x", outRetry, false},
		{"401 retry before route", 401, `{}`, "google/x", "google/x", outRetry, false},
		{"403 retry before route", 403, `{}`, "", "google/x", outRetry, false},
		{"404 retry before route", 404, `{}`, "", "google/x", outRetry, false},
		{"429 retry before route", 429, `{}`, "google/x", "google/x", outRetry, false},
		{"500 retry before route", 500, `{}`, "", "google/x", outRetry, true},
		{"502 retry before route", 502, `{}`, "", "google/x", outRetry, true},
		{"timeout status 0 -> retry", 0, `{}`, "", "google/x", outRetry, true},
		{"malformed 200 -> retry", 200, `{`, "google/x", "google/x", outRetry, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, countable := classifyToolProbe(c.status, []byte(c.body), c.routed, c.want)
			if got != c.outcome || countable != c.wantCountable {
				t.Errorf("classifyToolProbe(%d,%q,%q,%q) = (%v,%v), want (%v,%v)", c.status, c.body, c.routed, c.want, got, countable, c.outcome, c.wantCountable)
			}
		})
	}
}

// TestProbeModelTestHTTPCountable checks that a non-2xx /api/models/:id/test reply
// does not count toward the 3-strike retirement when the gateway is refusing the key
// (401/403) or rate-limiting (429), but that 5xx still does. These are exercised
// through probeModel on a custom row, which stops at /test for these statuses before
// any /v1 tool probe.
func TestProbeModelTestHTTPCountable(t *testing.T) {
	cases := []struct {
		name          string
		status        int
		wantOutcome   outcome
		wantCountable bool
	}{
		{"401 not countable", 401, outRetry, false},
		{"403 not countable", 403, outRetry, false},
		{"429 not countable", 429, outRetry, false},
		{"500 countable", 500, outRetry, true},
		{"503 countable", 503, outRetry, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(c.status)
				fmt.Fprint(w, `{"success":false}`)
			}))
			defer srv.Close()
			a := &app{base: srv.URL, client: srv.Client(), now: time.Now().Unix()}
			row := modelRow{ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom"}
			o, countable, detail := a.probeModel("tok", row, true)
			if o != c.wantOutcome || countable != c.wantCountable {
				t.Errorf("probeModel /test HTTP %d = (%v,%v) %q, want (%v,%v)", c.status, o, countable, detail, c.wantOutcome, c.wantCountable)
			}
		})
	}
}

func TestShouldProbe(t *testing.T) {
	now := time.Now().Unix()
	future := now + 3600
	past := now - 3600
	cases := []struct {
		name       string
		force      bool
		st         modelState
		appliedVer string
		wantTools  bool
		reProbeNT  bool
		want       bool
	}{
		{"force bypasses cooldown", true, modelState{Until: future}, "", true, false, true},
		{"future until blocks", false, modelState{Until: future}, "", true, false, false},
		{"past until ok", false, modelState{Until: past}, "", true, false, true},
		{"retry due", false, modelState{State: "retry", Until: past}, "", false, false, true},
		{"no_tools blocked by until", false, modelState{State: "no_tools", Until: future, CatalogVersion: "v1"}, "v1", false, true, false},
		{"no_tools reprobe on version change", false, modelState{State: "no_tools", Until: past, CatalogVersion: "v1"}, "v2", false, true, true},
		{"wantTools triggers", false, modelState{}, "", true, false, true},
		{"dead triggers", false, modelState{State: "dead", Until: past}, "", false, false, true},
		{"default no", false, modelState{}, "", false, false, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := shouldProbe(now, c.force, c.st, c.appliedVer, c.wantTools, c.reProbeNT); got != c.want {
				t.Errorf("shouldProbe(%v,%v,%+v,%q,%v,%v) = %v, want %v", now, c.force, c.st, c.appliedVer, c.wantTools, c.reProbeNT, got, c.want)
			}
		})
	}
}

// TestHasDueRetries guards the hourly wake predicate: only owned "retry" rows whose
// cooldown has expired count; non-owned, still-cooling, and non-retry rows do not.
func TestHasDueRetries(t *testing.T) {
	now := time.Now().Unix()
	cases := []struct {
		name string
		st   state
		want bool
	}{
		{"no models", state{Models: map[string]modelState{}}, false},
		{"due owned retry", state{Models: map[string]modelState{"google/gm-1": {Owned: true, State: "retry", Until: now - 3600}}}, true},
		{"owned retry with no until", state{Models: map[string]modelState{"google/gm-1": {Owned: true, State: "retry"}}}, true},
		{"retry still cooling", state{Models: map[string]modelState{"google/gm-1": {Owned: true, State: "retry", Until: now + 3600}}}, false},
		{"non-owned retry", state{Models: map[string]modelState{"google/gm-1": {State: "retry", Until: now - 3600}}}, false},
		{"owned no_tools due", state{Models: map[string]modelState{"google/gm-1": {Owned: true, State: "no_tools", Until: now - 3600}}}, false},
		{"owned ok", state{Models: map[string]modelState{"google/gm-1": {Owned: true, State: "ok"}}}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := hasDueRetries(now, c.st); got != c.want {
				t.Errorf("hasDueRetries = %v, want %v", got, c.want)
			}
		})
	}
}

// TestBuildCandidates uses the real feed shapes: models.dev keys provider ids at the
// top level of the document (no "providers" wrapper), OpenRouter nests its list in
// "data", and Free-LLM uses a "providers" array of slug objects.
func TestBuildCandidates(t *testing.T) {
	orData := `{"data":[
		{"id":"a:free","name":"A Free","context_length":8192,
			"supported_parameters":["tools"],"architecture":{"input_modalities":["text","image"]}},
		{"id":"~foo/x","name":"community","context_length":100,
			"supported_parameters":[],"architecture":{"input_modalities":["text"]}},
		{"id":"b:free","name":"B Free","context_length":4096,
			"supported_parameters":[],"architecture":{"input_modalities":["text"]}}
	]}`

	provData := `{"providers":[
		{"slug":"google-ai-studio","models":[
			{"id":"gm-1","name":"Gemini 1","kind":"chat","vision":true,"context_tokens":100000},
			{"id":"gm-2","name":"Gemini Img","kind":"image","vision":false,"context_tokens":5000}
		]},
		{"slug":"z-ai","models":[
			{"id":"zp-1","name":"GLM Flash","kind":"chat","vision":false,"context_tokens":128000}
		]},
		{"slug":"zhipu-bigmodel","models":[
			{"id":"zp-open","name":"GLM open.bigmodel.cn","kind":"chat","vision":false,"context_tokens":128000}
		]},
		{"slug":"amd-radeon-cloud-china","models":[
			{"id":"rd-1","name":"Radeon 1","kind":"chat","vision":false,"context_tokens":null}
		]},
		{"slug":"nvidia-nim","models":[
			{"id":"nv-1","name":"NVIDIA 1","kind":"chat","vision":false,"context_tokens":20000}
		]}
	]}`

	mdData := `{
		"google":{"models":{"gm-1":{"name":"Gemini","tool_call":true,"attachment":true,
			"modalities":{"input":["text","image"],"output":["text"]},
			"limit":{"context":1048576,"output":65536}}}},
		"zai":{"models":{"zp-1":{"name":"GLM","tool_call":false,"attachment":false,
			"modalities":{"input":["text"]},"limit":{"context":128000}}}},
		"zhipuai":{"models":{"zp-open":{"name":"GLM other console","tool_call":true,
			"attachment":false,"modalities":{"input":["text"]},"limit":{"context":999999}}}},
		"zhipu-bigmodel":{"models":{"zp-open":{"tool_call":true}}},
		"amd":{"models":{"rd-1":{"name":"Radeon Model","tool_call":true,"attachment":true,
			"modalities":{"input":["text","image"]},"limit":{"context":131072}}}},
		"nvidia":{"models":{"nv-1":{"name":"NVIDIA","tool_call":false,"attachment":false,
			"modalities":{"input":["text"]},"limit":{"context":5000}}}}
	}`

	allowed := map[string]bool{"openrouter": true, "google": true, "zhipu": true, "radeon": true}
	got, err := buildCandidates([]byte(orData), []byte(provData), []byte(mdData), allowed)
	if err != nil {
		t.Fatalf("buildCandidates: %v", err)
	}
	byKey := map[string]candidate{}
	for _, c := range got {
		byKey[c.Platform+"/"+c.ModelId] = c
	}

	if c := byKey["openrouter/a:free"]; c.ContextWindow != 8192 || !c.SupportsTools || !c.SupportsVision {
		t.Errorf("openrouter/a:free = %+v, want ctx 8192 tools true vision true", c)
	}
	if _, ok := byKey["openrouter/~foo/x"]; ok {
		t.Error("community ~route must be skipped")
	}
	if c := byKey["openrouter/b:free"]; c.ContextWindow != 4096 || c.SupportsTools || c.SupportsVision {
		t.Errorf("openrouter/b:free = %+v, want ctx 4096 tools false vision false", c)
	}
	// Smallest positive context across the contributing feeds wins.
	if c := byKey["google/gm-1"]; c.ContextWindow != 100000 || !c.SupportsTools || !c.SupportsVision {
		t.Errorf("google/gm-1 = %+v, want ctx 100000 tools true vision true", c)
	}
	if _, ok := byKey["google/gm-2"]; ok {
		t.Error("image-kind model must be skipped")
	}
	// Zhipu pools only the z.ai console: slug "z-ai" and models.dev key "zai".
	if c := byKey["zhipu/zp-1"]; c.ContextWindow != 128000 || c.SupportsTools || c.SupportsVision {
		t.Errorf("zhipu/zp-1 = %+v, want ctx 128000 tools false vision false", c)
	}
	if _, ok := byKey["zhipu/zp-open"]; ok {
		t.Error("open.bigmodel.cn console (zhipu-bigmodel / zhipuai) must never be pooled")
	}
	// The gateway's "radeon" host is models.dev's "amd" provider; its context comes
	// only from models.dev because Free-LLM reports context_tokens null.
	if c := byKey["radeon/rd-1"]; c.ContextWindow != 131072 || !c.SupportsTools || !c.SupportsVision {
		t.Errorf("radeon/rd-1 = %+v, want ctx 131072 tools true vision true", c)
	}
	if _, ok := byKey["nvidia/nv-1"]; ok {
		t.Error("nvidia not in allowed platforms must be skipped")
	}
	if len(byKey) != 5 {
		t.Errorf("candidate pool = %d entries (%v), want 5", len(byKey), keysOf(byKey))
	}
}

func keysOf[T any](m map[string]T) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func TestBuildCandidatesRejectsBadFeedJSON(t *testing.T) {
	good := `{"data":[]}`
	goodProv := `{"providers":[]}`
	goodMD := `{"google":{"models":{}}}`
	allowed := map[string]bool{"openrouter": true, "google": true}
	cases := []struct {
		name                     string
		orData, provData, mdData string
	}{
		{"openrouter", `{`, goodProv, goodMD},
		{"Free-LLM", good, `{"providers":[`, goodMD},
		{"models.dev", good, goodProv, `{`},
		{"models.dev wrapped in a string", good, goodProv, `"https://models.dev/api.json`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out, err := buildCandidates([]byte(c.orData), []byte(c.provData), []byte(c.mdData), allowed)
			if err == nil {
				t.Errorf("%s feed with invalid JSON returned %d candidates and no error", c.name, len(out))
			}
		})
	}
}

// TestBuildCandidatesIgnoresProvidersWrapper documents the trap: models.dev has no
// "providers" object, so metadata buried under one must not leak into the pool.
func TestBuildCandidatesIgnoresProvidersWrapper(t *testing.T) {
	orData := `{"data":[]}`
	provData := `{"providers":[{"slug":"google-ai-studio","models":[
		{"id":"gm-1","name":"Gemini 1","kind":"chat","vision":false,"context_tokens":100000}]}]}`
	wrapped := `{"providers":{"google":{"models":{"gm-1":{"name":"Wrapped","tool_call":true,
		"attachment":true,"modalities":{"input":["image"]},"limit":{"context":1048576}}}}}}`

	got, err := buildCandidates([]byte(orData), []byte(provData), []byte(wrapped),
		map[string]bool{"google": true})
	if err != nil {
		t.Fatalf("buildCandidates: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("candidate pool = %+v, want only the Free-LLM row", got)
	}
	c := got[0]
	if c.Platform != "google" || c.ModelId != "gm-1" || c.ContextWindow != 100000 || c.SupportsTools || c.SupportsVision {
		t.Errorf("candidate = %+v, want Free-LLM metadata only (ctx 100000, tools false, vision false)", c)
	}
}

// TestWritePathsSendAdminToken drives probeModel, record and addMissing against a stub
// gateway: the admin API (model /test, PATCH, DELETE, POST) must always carry the
// admin bearer token, /v1 keeps the unified api-key, and a candidate without a known
// context sends "contextWindow": null rather than 0.
func TestWritePathsSendAdminToken(t *testing.T) {
	type seen struct {
		method, path, auth, body string
	}
	var seenReqs []seen
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body: %v", err)
		}
		seenReqs = append(seenReqs, seen{r.Method, r.URL.Path, r.Header.Get("Authorization"), string(b)})
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == "POST" && strings.HasSuffix(r.URL.Path, "/test"):
			fmt.Fprint(w, `{"success":true}`)
		case r.Method == "POST" && r.URL.Path == "/v1/chat/completions":
			var probe struct {
				Model      string `json:"model"`
				ToolChoice string `json:"tool_choice"`
				MaxTokens  int    `json:"max_tokens"`
				Tools      []any  `json:"tools"`
			}
			if err := json.Unmarshal(b, &probe); err != nil {
				t.Errorf("unmarshaling /v1 probe: %v", err)
			}
			if probe.Model != "google:gm-1" && probe.Model != "google:gm-9" && probe.Model != "google:gm-8" {
				t.Errorf("probe model = %q, want google:gm-1", probe.Model)
			}
			if probe.ToolChoice != "auto" {
				t.Errorf("probe tool_choice = %q, want auto", probe.ToolChoice)
			}
			if probe.MaxTokens != 2048 {
				t.Errorf("probe max_tokens = %d, want 2048", probe.MaxTokens)
			}
			if len(probe.Tools) != 2 {
				t.Errorf("probe tools count = %d, want 2", len(probe.Tools))
			}
			// The gateway echoes the pinned route member as platform/modelId.
			w.Header().Set("X-Routed-Via", "google/"+strings.TrimPrefix(probe.Model, "google:"))
			fmt.Fprint(w, `{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"id":"1","function":{"name":"edit"}}]}}]}`)
		case r.Method == "POST" && r.URL.Path == "/api/models":
			w.WriteHeader(201)
			fmt.Fprint(w, `{"id":77}`)
		case r.Method == "DELETE" && strings.HasSuffix(r.URL.Path, "/api/models/"):
			fmt.Fprint(w, `{"tombstoned":false}`)
		default:
			fmt.Fprint(w, `{"ok":true}`)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	apiKey := filepath.Join(dir, "api-key")
	if err := os.WriteFile(apiKey, []byte("client-key\n"), 0o600); err != nil {
		t.Fatalf("writing api-key: %v", err)
	}
	newApp := func() *app {
		return &app{
			base: srv.URL, apply: true, now: time.Now().Unix(), client: srv.Client(),
			apiKey: apiKey, stateDir: dir,
			st: state{Models: map[string]modelState{}},
		}
	}
	const adminToken = "admin-token"
	find := func(method, path string) seen {
		for _, s := range seenReqs {
			if s.method == method && s.path == path {
				return s
			}
		}
		t.Fatalf("no %s %s request reached the stub gateway (saw %d requests)", method, path, len(seenReqs))
		return seen{}
	}
	wantAuth := func(label, got string) {
		if got != "Bearer "+adminToken {
			t.Errorf("%s sent Authorization %q, want %q", label, got, "Bearer "+adminToken)
		}
	}

	// probeModel: DB-pinned /test with the admin token, tool probe with the api-key.
	a := newApp()
	row := modelRow{ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: true}
	o, _, detail := a.probeModel(adminToken, row, true)
	if o != outOK {
		t.Errorf("probeModel = %v (%s), want outOK", o, detail)
	}
	wantAuth("POST /api/models/7/test", find("POST", "/api/models/7/test").auth)
	if got := find("POST", "/v1/chat/completions").auth; got != "Bearer client-key" {
		t.Errorf("tool probe sent Authorization %q, want %q", got, "Bearer client-key")
	}

	// record: every PATCH and DELETE carries the admin token.
	// record(..., outRetry, false) sends 0 PATCH requests for an owned model.
	a = newApp()
	a.models = map[int]modelRow{7: row}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry"}
	seenReqs = nil
	a.record(adminToken, "google/gm-1", 7, outRetry, false)
	if len(seenReqs) != 0 {
		t.Errorf("record(outRetry, false) sent %d requests, want 0 PATCH requests", len(seenReqs))
	}

	a = newApp()
	a.models = map[int]modelRow{7: row}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry"}
	seenReqs = nil
	a.record(adminToken, "google/gm-1", 7, outNoTools, false)
	wantAuth("PATCH supportsTools=false", find("PATCH", "/api/models/7").auth)
	if body := find("PATCH", "/api/models/7").body; !strings.Contains(body, `"supportsTools":false`) {
		t.Errorf("PATCH body = %s, want supportsTools:false", body)
	}

	seenReqs = nil
	a = newApp()
	a.models = map[int]modelRow{7: row}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry"}
	a.record(adminToken, "google/gm-1", 7, outDead, true)
	wantAuth("DELETE dead owned row", find("DELETE", "/api/models/7").auth)
	if st := a.st.Models["google/gm-1"]; st.Owned || st.State != "dead" {
		t.Errorf("after outDead state = %+v, want owned false, state dead", st)
	}

	seenReqs = nil
	a = newApp()
	a.models = map[int]modelRow{7: {ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: false}}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry"}
	a.record(adminToken, "google/gm-1", 7, outOK, true)
	wantAuth("PATCH enabled=true", find("PATCH", "/api/models/7").auth)
	if body := find("PATCH", "/api/models/7").body; !strings.Contains(body, `"enabled":true`) || !strings.Contains(body, `"fallbackEnabled":true`) {
		t.Errorf("PATCH body = %s, want enabled:true and fallbackEnabled:true", body)
	}

	// reprobeOwned re-enabling an owned row: the same dual PATCH must carry both flags.
	seenReqs = nil
	a = newApp()
	a.models = map[int]modelRow{7: {ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: false}}
	a.byKey = map[string]modelRow{"google/gm-1": a.models[7]}
	a.candidates = map[string]candidate{"google/gm-1": {Platform: "google", ModelId: "gm-1", SupportsTools: false}}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry"}
	a.reprobeOwned(adminToken)
	// First PATCH re-enables; the model test then succeeds so record(outOK) sees an
	// enabled row in a.models and does not re-patch, leaving exactly one dual PATCH.
	wantAuth("reprobe re-enable PATCH", find("PATCH", "/api/models/7").auth)
	if body := find("PATCH", "/api/models/7").body; !strings.Contains(body, `"enabled":true`) || !strings.Contains(body, `"fallbackEnabled":true`) {
		t.Errorf("reprobe PATCH body = %s, want enabled:true and fallbackEnabled:true", body)
	}
	if st := a.st.Models["google/gm-1"]; st.State != "ok" {
		t.Errorf("after reprobe state = %+v, want state ok", st)
	}

	// addMissing: a candidate with no known context window sends null, not 0.
	seenReqs = nil
	a = newApp()
	a.candidates = map[string]candidate{"google/gm-9": {Platform: "google", ModelId: "gm-9", DisplayName: "GM 9", SupportsTools: true}}
	a.addMissing(adminToken)
	post := find("POST", "/api/models")
	wantAuth("POST /api/models", post.auth)
	var body map[string]any
	if err := json.Unmarshal([]byte(post.body), &body); err != nil {
		t.Fatalf("POST /api/models body %q did not parse: %v", post.body, err)
	}
	if v, ok := body["contextWindow"]; !ok || v != nil {
		t.Errorf("POST /api/models contextWindow = %v (present=%v), want null", v, ok)
	}
	if v, ok := body["supportsVision"]; !ok || v != false {
		t.Errorf("POST /api/models supportsVision = %v (present=%v), want false", v, ok)
	}
	if st := a.st.Models["google/gm-9"]; st.ID != 77 || !st.Owned {
		t.Errorf("after add state = %+v, want id 77 owned true", st)
	}

	// A known context window is sent as a plain number.
	seenReqs = nil
	a = newApp()
	a.candidates = map[string]candidate{"google/gm-8": {Platform: "google", ModelId: "gm-8", DisplayName: "GM 8", ContextWindow: 128000, SupportsVision: true, SupportsTools: true}}
	a.addMissing(adminToken)
	if err := json.Unmarshal([]byte(find("POST", "/api/models").body), &body); err != nil {
		t.Fatalf("POST /api/models body did not parse: %v", err)
	}
	if body["contextWindow"] != float64(128000) || body["supportsVision"] != true {
		t.Errorf("POST /api/models body = %s, want contextWindow 128000 and supportsVision true", find("POST", "/api/models").body)
	}

	// The 3rd countable outRetry retires the owned row: DELETE + owned false, dead.
	seenReqs = nil
	a = newApp()
	a.models = map[int]modelRow{7: row}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry", RetryCount: 2}
	a.record(adminToken, "google/gm-1", 7, outRetry, true)
	wantAuth("DELETE retired owned row", find("DELETE", "/api/models/7").auth)
	st := a.st.Models["google/gm-1"]
	if st.Owned || st.State != "dead" || st.RetryCount != 3 {
		t.Errorf("after 3rd countable retry state = %+v, want owned false, state dead, retryCount 3", st)
	}

	// A non-countable retry does not accumulate toward retirement.
	seenReqs = nil
	a = newApp()
	a.models = map[int]modelRow{7: row}
	a.st.Models["google/gm-1"] = modelState{ID: 7, Owned: true, State: "retry", RetryCount: 2}
	a.record(adminToken, "google/gm-1", 7, outRetry, false)
	st = a.st.Models["google/gm-1"]
	if st.RetryCount != 2 || st.State != "retry" || !st.Owned {
		t.Errorf("after non-countable retry state = %+v, want retryCount 2, state retry, owned true", st)
	}
}

// TestAddMissingSkips409 guards the catalog-sync race: when POST /api/models returns
// 409 (another pass added the row mid-flight), addMissing logs a note, skips the row,
// and never fails the run.
func TestAddMissingSkips409(t *testing.T) {
	var posts []int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" && r.URL.Path == "/api/models" {
			posts = append(posts, 1)
			w.WriteHeader(409)
			fmt.Fprint(w, `{"error":{"message":"already exists"}}`)
			return
		}
		w.WriteHeader(404)
		fmt.Fprint(w, `{}`)
	}))
	defer srv.Close()

	a := &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix()}
	a.st = state{Models: map[string]modelState{}}
	a.candidates = map[string]candidate{"google/gm-9": {Platform: "google", ModelId: "gm-9", DisplayName: "GM 9", SupportsTools: true}}
	a.failFn = func(err error) { t.Fatalf("addMissing failed the run on a 409: %v", err) }
	a.addMissing("tok")
	if len(posts) != 1 {
		t.Errorf("POST /api/models sent %d times, want 1", len(posts))
	}
	if st, ok := a.st.Models["google/gm-9"]; ok {
		t.Errorf("409-skipped row left state %+v, want no state entry", st)
	}
}

// TestRecordKeepsOwnedOnDeleteError guards that a DELETE failure never turns a row
// dead: outDead and the 3rd countable outRetry only tombstone the row when the delete
// actually succeeds; on error the row stays owned and is re-probed as "retry".
func TestRecordKeepsOwnedOnDeleteError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "DELETE" {
			w.WriteHeader(500)
			fmt.Fprint(w, `{"error":{"message":"boom"}}`)
			return
		}
		w.WriteHeader(200)
		fmt.Fprint(w, `{}`)
	}))
	defer srv.Close()

	// outDead with a failed delete keeps the row owned and sets it back to retry.
	a := &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix()}
	a.st.Models = map[string]modelState{"google/gm-1": {ID: 7, Owned: true, State: "ok"}}
	a.record("tok", "google/gm-1", 7, outDead, true)
	if st := a.st.Models["google/gm-1"]; !st.Owned || st.State != "retry" {
		t.Errorf("outDead with failed delete = %+v, want owned true, state retry", st)
	}

	// The 3rd countable outRetry with a failed delete likewise stays owned + retry.
	a = &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix()}
	a.st.Models = map[string]modelState{"google/gm-1": {ID: 7, Owned: true, State: "retry", RetryCount: 2}}
	a.record("tok", "google/gm-1", 7, outRetry, true)
	if st := a.st.Models["google/gm-1"]; !st.Owned || st.State != "retry" || st.RetryCount != 3 {
		t.Errorf("3rd retry with failed delete = %+v, want owned true, state retry, retryCount 3", st)
	}
}

// TestActionPrefix checks that only a dry run promises with "planned: "; an --apply run
// logs what it actually did, so latest.log stays truthful.
func TestActionPrefix(t *testing.T) {
	dry := &app{}
	dry.action("add google/gm-1")
	if got := strings.Join(dry.log, "|"); got != "planned: add google/gm-1" {
		t.Errorf("dry-run log = %q, want %q", got, "planned: add google/gm-1")
	}
	live := &app{apply: true}
	live.action("add google/gm-1")
	if got := strings.Join(live.log, "|"); got != "add google/gm-1" {
		t.Errorf("--apply log = %q, want %q", got, "add google/gm-1")
	}
}

// TestCleanupHandoverAbortsOnFeedVanish guards US-003: more than 5 feed-disappeared
// owned rows are refused with one recorded error, an ERROR log line, zero deletions,
// and the state entries left untouched (the run continues instead of aborting, so
// patchCatalog/reprobeOwned/addMissing/filterQuality are not starved); catalog
// handovers do not count toward the limit and all proceed.
func TestCleanupHandoverAbortsOnFeedVanish(t *testing.T) {
	var deletes []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "DELETE" {
			deletes = append(deletes, r.URL.Path)
			fmt.Fprint(w, `{"tombstoned":false}`)
			return
		}
		w.WriteHeader(404)
		fmt.Fprint(w, `{}`)
	}))
	defer srv.Close()

	mkApp := func() *app {
		a := &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix()}
		a.st.Models = map[string]modelState{}
		a.byKey = map[string]modelRow{}
		// Platform coverage from the feeds: one candidate on "google" makes every other
		// google-owned row a feed-disappearance.
		a.candidates = map[string]candidate{"google/only-survives": {Platform: "google", ModelId: "only-survives"}}
		return a
	}

	// 6 feed-disappeared owned rows: must be refused with one error and zero deletions.
	a := mkApp()
	for i := 1; i <= 6; i++ {
		key := fmt.Sprintf("google/vanished-%d", i)
		a.byKey[key] = modelRow{ID: i, Platform: "google", ModelId: fmt.Sprintf("vanished-%d", i), Source: "custom", Enabled: true}
		a.st.Models[key] = modelState{ID: i, Owned: true, State: "retry"}
	}
	deletes = nil
	a.cleanupHandover("tok")
	if a.errs != 1 {
		t.Errorf("feed-vanish refusal errs = %d, want 1", a.errs)
	}
	refused := false
	for _, l := range a.log {
		if strings.HasPrefix(l, "ERROR: ") && strings.Contains(l, "refusing to delete 6 feed-disappeared owned rows (limit 5)") {
			refused = true
		}
	}
	if !refused {
		t.Errorf("feed-vanish refusal log = %v, want an ERROR line", a.log)
	}
	if len(deletes) != 0 {
		t.Errorf("feed-vanish refusal deleted %d rows (%v), want 0", len(deletes), deletes)
	}
	if len(a.st.Models) != 6 {
		t.Errorf("state rows after refusal = %d, want 6 untouched", len(a.st.Models))
	}

	// 6 catalog handovers are NOT feed disappearances: all must be deleted.
	a = mkApp()
	for i := 1; i <= 6; i++ {
		key := fmt.Sprintf("openrouter/cat-%d", i)
		a.byKey[key] = modelRow{ID: i, Platform: "openrouter", ModelId: fmt.Sprintf("cat-%d", i), Source: "custom", Enabled: true}
		a.st.Models[key] = modelState{ID: i, Owned: true, State: "retry"}
		a.catalogDoc.Models = append(a.catalogDoc.Models, struct {
			Platform string `json:"platform"`
			ModelId  string `json:"modelId"`
			Enabled  *bool  `json:"enabled"`
		}{Platform: "openrouter", ModelId: fmt.Sprintf("cat-%d", i)})
	}
	deletes = nil
	a.cleanupHandover("tok")
	if len(deletes) != 6 {
		t.Errorf("catalog handover deletions = %d (%v), want 6", len(deletes), deletes)
	}
	if len(a.st.Models) != 0 {
		t.Errorf("state rows after catalog handovers = %d, want 0", len(a.st.Models))
	}
}

// TestCleanupHandoverSkipsDisabledCatalog guards that an explicitly-disabled catalog row
// is left alone rather than handed over and deleted.
func TestCleanupHandoverSkipsDisabledCatalog(t *testing.T) {
	var deletes []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "DELETE" {
			deletes = append(deletes, r.URL.Path)
			fmt.Fprint(w, `{"tombstoned":false}`)
			return
		}
		w.WriteHeader(404)
		fmt.Fprint(w, `{}`)
	}))
	defer srv.Close()

	a := &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix()}
	falsev := false
	a.catalogDoc.Models = append(a.catalogDoc.Models, struct {
		Platform string `json:"platform"`
		ModelId  string `json:"modelId"`
		Enabled  *bool  `json:"enabled"`
	}{Platform: "google", ModelId: "gm-keep", Enabled: &falsev})
	a.byKey = map[string]modelRow{"google/gm-keep": {ID: 1, Platform: "google", ModelId: "gm-keep", Source: "custom", Enabled: true}}
	a.st.Models = map[string]modelState{"google/gm-keep": {ID: 1, Owned: true, State: "retry"}}
	a.candidates = map[string]candidate{}
	a.cleanupHandover("tok")
	if len(deletes) != 0 {
		t.Errorf("disabled catalog row deleted %d rows (%v), want 0", len(deletes), deletes)
	}
	if st, ok := a.st.Models["google/gm-keep"]; !ok || !st.Owned {
		t.Errorf("disabled catalog owned row was removed: %+v, want kept owned", st)
	}
}

// TestResolveCatalogRank covers exact-match, X.y->X minor-version borrowing, the
// no-cross-minor guard, placeholder/finetune rejection, tier tie-breaking, and the
// unknown-model fallthrough.
func TestResolveCatalogRank(t *testing.T) {
	catalog := map[int]modelRow{
		1: {ModelId: "google/qwen3.8-27b", Source: "catalog", SizeLabel: "Frontier", IntelligenceRank: 39},
		2: {ModelId: "google/qwen3.8-27b", Source: "catalog", SizeLabel: "Large", IntelligenceRank: 55},
		3: {ModelId: "deepseek/deepseek-v4-flash", Source: "catalog", SizeLabel: "Large", IntelligenceRank: 59},
		4: {ModelId: "z-ai/qwen3.8-27b", Source: "catalog", SizeLabel: "Medium", IntelligenceRank: 89},
		// placeholders / finetunes / wrong source must never be borrowed
		5:  {ModelId: "google/gateway", Source: "catalog", SizeLabel: "Gateway", IntelligenceRank: 50},
		6:  {ModelId: "google/community", Source: "catalog", SizeLabel: "Community", IntelligenceRank: 50},
		7:  {ModelId: "google/blank", Source: "catalog", SizeLabel: "Large", IntelligenceRank: 0},
		8:  {ModelId: "google/dash", Source: "catalog", SizeLabel: "Large", IntelligenceRank: 200},
		9:  {ModelId: "google/qwen3.8-chimerax", Source: "catalog", SizeLabel: "Frontier", IntelligenceRank: 40},
		10: {ModelId: "openrouter/foo", Source: "custom", SizeLabel: "Frontier", IntelligenceRank: 40},
		11: {ModelId: "google/gemini-3.8-flash", Source: "catalog", SizeLabel: "Large", IntelligenceRank: 88},
	}
	cases := []struct {
		name     string
		modelID  string
		wantRank int
		wantTier string
		wantOK   bool
	}{
		{"exact match highest tier then lowest rank", "Qwen3.8-27B", 39, "Frontier", true},
		{"exact match normalized strips :free and vendor prefix", "google/qwen3.8-27b:free", 39, "Frontier", true},
		{"X.y to X minor drop", "DeepSeek-V4.1-Flash", 59, "Large", true},
		{"no cross-minor qwen 3.6 vs 3.8", "qwen3.6-27b", 0, "", false},
		{"no cross-minor gemini 3.5 vs 3.8", "gemini-3.5-flash", 0, "", false},
		{"placeholder Gateway rejected", "gateway", 0, "", false},
		{"placeholder Community rejected", "community", 0, "", false},
		{"empty placeholder rejected", "", 0, "", false},
		{"em-dash placeholder rejected", "—", 0, "", false},
		{"rank at least 200 rejected", "dash", 0, "", false},
		{"finetune suffix rejected", "Qwen3.8-Chimerax", 0, "", false},
		{"unknown model", "totally-unknown", 0, "", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			rank, tier, ok := resolveCatalogRank(c.modelID, catalog)
			if rank != c.wantRank || tier != c.wantTier || ok != c.wantOK {
				t.Errorf("resolveCatalogRank(%q) = (%d,%q,%v), want (%d,%q,%v)", c.modelID, rank, tier, ok, c.wantRank, c.wantTier, c.wantOK)
			}
		})
	}

	// Tie-break: same model present under two vendors with the same tier -> the lower
	// intelligenceRank wins.
	tie := map[int]modelRow{
		1: {ModelId: "nvidia/qwen3.8-27b", Source: "catalog", SizeLabel: "Medium", IntelligenceRank: 89},
		2: {ModelId: "google/qwen3.8-27b", Source: "catalog", SizeLabel: "Medium", IntelligenceRank: 70},
	}
	rank, tier, ok := resolveCatalogRank("qwen3.8-27b", tie)
	if rank != 70 || tier != "Medium" || !ok {
		t.Errorf("tie-break resolveCatalogRank = (%d,%q,%v), want (70, Medium, true)", rank, tier, ok)
	}
}

// TestApplyBorrowedRank drives the borrow patch: on --apply it PATCHes both
// intelligenceRank and sizeLabel together and remembers what it borrowed; a manual UI
// edit is respected (no re-borrow), and a dry run logs without patching.
func TestApplyBorrowedRank(t *testing.T) {
	var patches []struct{ path, body string }
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "PATCH" {
			b, _ := io.ReadAll(r.Body)
			patches = append(patches, struct{ path, body string }{r.URL.Path, string(b)})
		}
		fmt.Fprint(w, `{"ok":true}`)
	}))
	defer srv.Close()

	a := &app{base: srv.URL, apply: true, client: srv.Client()}
	a.models = map[int]modelRow{
		1: {ID: 1, ModelId: "google/qwen3.8-27b", Source: "catalog", SizeLabel: "Frontier", IntelligenceRank: 39},
	}
	// --apply borrows both fields on a row that has no manual rank yet.
	st := a.applyBorrowedRank("tok", "google/qwen3.8-27b", 7, modelRow{ID: 7, Platform: "google", ModelId: "qwen3.8-27b", Source: "custom"}, modelState{})
	if len(patches) != 1 {
		t.Fatalf("apply PATCHes = %d, want 1", len(patches))
	}
	if p := patches[0].body; !strings.Contains(p, `"intelligenceRank":39`) || !strings.Contains(p, `"sizeLabel":"Frontier"`) {
		t.Errorf("borrow PATCH body = %s, want intelligenceRank 39 and sizeLabel Frontier", p)
	}
	if st.BorrowedRank != 39 || st.BorrowedTier != "Frontier" {
		t.Errorf("borrowed state = %+v, want BorrowedRank 39 BorrowedTier Frontier", st)
	}

	// A manual UI edit (row no longer matches what we borrowed) is respected: no PATCH.
	patches = nil
	st2 := a.applyBorrowedRank("tok", "google/qwen3.8-27b", 7, modelRow{ID: 7, Platform: "google", ModelId: "qwen3.8-27b", Source: "custom", IntelligenceRank: 12, SizeLabel: "Small"}, modelState{BorrowedRank: 39, BorrowedTier: "Frontier"})
	if len(patches) != 0 {
		t.Errorf("manual-edit borrow made %d PATCHes, want 0", len(patches))
	}
	if st2.BorrowedRank != 39 {
		t.Errorf("manual-edit changed BorrowedRank to %d, want untouched 39", st2.BorrowedRank)
	}

	// A dry run logs the borrow but never PATCHes.
	patches = nil
	dry := &app{base: srv.URL, apply: false, client: srv.Client()}
	dry.models = a.models
	dry.applyBorrowedRank("tok", "google/qwen3.8-27b", 7, modelRow{ID: 7, Platform: "google", ModelId: "qwen3.8-27b", Source: "custom"}, modelState{})
	if len(patches) != 0 {
		t.Errorf("dry-run borrow made %d PATCHes, want 0", len(patches))
	}
	if !strings.Contains(strings.Join(dry.log, "|"), "planned: google/qwen3.8-27b (#7) borrow sizeLabel=Frontier intelligenceRank=39") {
		t.Errorf("dry-run log = %v, want planned borrow line", dry.log)
	}
}

// TestFormatNotification drives the desktop-notification builder: a silent no-op when
// nothing changed, plain-text bullets capped at 3 with a "+N more" trailer, a critical
// error-only summary, both added + error, and never any HTML markup tags.
func TestFormatNotification(t *testing.T) {
	t.Run("silent no-op", func(t *testing.T) {
		u, s, b, send := formatNotification(nil, nil, 0)
		if send || u != "" || s != "" || b != "" {
			t.Errorf("no-op = (%q,%q,%q,send=%v), want all empty, send=false", u, s, b, send)
		}
	})

	t.Run("normal additions capped at three bullets", func(t *testing.T) {
		added := []string{"google/gm-1", "openrouter/a:free", "zhipu/zp-1", "radeon/rd-1"}
		u, s, b, send := formatNotification(added, nil, 0)
		if !send {
			t.Fatal("additions must send")
		}
		if u != "normal" {
			t.Errorf("urgency = %q, want normal", u)
		}
		if s != "Models synced (+4)" {
			t.Errorf("summary = %q, want %q", s, "Models synced (+4)")
		}
		want := "\u2022 google/gm-1\n\u2022 openrouter/a:free\n\u2022 zhipu/zp-1\n(+1 more)"
		if b != want {
			t.Errorf("body = %q, want %q", b, want)
		}
	})

	t.Run("critical error only", func(t *testing.T) {
		log := []string{"candidate pool: 5 free LLMs", "ERROR: POST /api/models: HTTP 500: internal", "done"}
		u, s, b, send := formatNotification(nil, log, 1)
		if !send || u != "critical" {
			t.Errorf("send=%v urgency=%q, want send=true critical", send, u)
		}
		if s != "Models sync failed" {
			t.Errorf("summary = %q, want %q", s, "Models sync failed")
		}
		if b != "ERROR: POST /api/models: HTTP 500: internal" {
			t.Errorf("body = %q, want first ERROR line", b)
		}
	})

	t.Run("both added and error", func(t *testing.T) {
		added := []string{"google/gm-1"}
		log := []string{"ERROR: delete google/gm-9 (#3): boom"}
		u, s, b, send := formatNotification(added, log, 2)
		if !send || u != "critical" {
			t.Errorf("send=%v urgency=%q, want send=true critical", send, u)
		}
		if s != "Models synced (+1, 2 errors)" {
			t.Errorf("summary = %q, want %q", s, "Models synced (+1, 2 errors)")
		}
		want := "ERROR: delete google/gm-9 (#3): boom\n\u2022 google/gm-1"
		if b != want {
			t.Errorf("body = %q, want %q", b, want)
		}
	})

	t.Run("no HTML markup tags", func(t *testing.T) {
		// The builder only emits plain text bullets; it never emits markup tags.
		u, s, b, send := formatNotification([]string{"google/gm-1", "openrouter/a:free", "zhipu/zp-1", "radeon/rd-1"}, []string{"ERROR: delete google/gm-9 (#3): boom"}, 1)
		if !send {
			t.Fatal("expected send")
		}
		if strings.Contains(u+s+b, "<") || strings.Contains(u+s+b, ">") {
			t.Errorf("notification contains markup tags: %q %q %q", u, s, b)
		}
	})
}

// TestNotifyArgs guards US-004: the transient systemd-run unit gets PATH via
// --setenv placed before --, and the trailing positional args are unchanged.
func TestNotifyArgs(t *testing.T) {
	args := notifyArgs("normal", "summary", "body", "/log/latest.log", "/a:/b")
	sys := []string{"systemd-run", "--user", "--quiet", "--collect", "--setenv=PATH=/a:/b", "--"}
	if len(args) < len(sys) {
		t.Fatalf("too few args: %q", args)
	}
	if fmt.Sprint(args[:len(sys)]) != fmt.Sprint(sys) {
		t.Errorf("prefix mismatch: got %q want %q", args[:len(sys)], sys)
	}
	setenv := -1
	dashDash := -1
	for i, a := range args {
		switch a {
		case "--setenv=PATH=/a:/b":
			setenv = i
		case "--":
			dashDash = i
		}
	}
	if setenv < 0 || dashDash < 0 || setenv > dashDash {
		t.Errorf("--setenv must appear before --: setenv=%d dashdash=%d", setenv, dashDash)
	}
	tail := args[len(args)-4:]
	want := []string{"normal", "summary", "body", "/log/latest.log"}
	if fmt.Sprint(tail) != fmt.Sprint(want) {
		t.Errorf("trailing args mismatch: got %q want %q", tail, want)
	}
}

// TestReprobeOwnedRestoresSupportsTools guards US-001: a stale no_tools owned row that
// the feed now advertises as tool-capable (candidate.SupportsTools=true) is flipped to
// supportsTools=true before its probe so the router routes the tool call, and flipped
// back to false when the probe retries. A successful probe leaves the row state ok with
// supportsTools true.
func TestReprobeOwnedRestoresSupportsTools(t *testing.T) {
	probeStatus := 200 // mutated per sub-case to shape the /v1 probe outcome
	var patches []struct{ path, body string }
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "PATCH" {
			b, _ := io.ReadAll(r.Body)
			patches = append(patches, struct{ path, body string }{r.URL.Path, string(b)})
			fmt.Fprint(w, `{"ok":true}`)
			return
		}
		if r.Method == "POST" && strings.HasSuffix(r.URL.Path, "/test") {
			fmt.Fprint(w, `{"success":true}`)
			return
		}
		if r.Method == "POST" && r.URL.Path == "/v1/chat/completions" {
			w.Header().Set("X-Routed-Via", "google/gm-1")
			if probeStatus == 200 {
				fmt.Fprint(w, `{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"id":"1","function":{"name":"edit"}}]}}]}`)
			} else {
				w.WriteHeader(probeStatus)
				fmt.Fprint(w, `{"error":{"message":"upstream unavailable"}}`)
			}
			return
		}
		fmt.Fprint(w, `{}`)
	}))
	defer srv.Close()

	dir := t.TempDir()
	apiKey := filepath.Join(dir, "api-key")
	if err := os.WriteFile(apiKey, []byte("client-key\n"), 0o600); err != nil {
		t.Fatalf("writing api-key: %v", err)
	}
	newApp := func() *app {
		a := &app{base: srv.URL, apply: true, force: true, now: time.Now().Unix(), client: srv.Client(), apiKey: apiKey}
		a.st.Models = map[string]modelState{
			"google/gm-1": {ID: 7, Owned: true, State: "no_tools"},
		}
		a.byKey = map[string]modelRow{"google/gm-1": {ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: true, SupportsTools: false}}
		a.candidates = map[string]candidate{"google/gm-1": {Platform: "google", ModelId: "gm-1", SupportsTools: true}}
		return a
	}
	supportsToolsFlips := func() []string {
		var out []string
		for _, p := range patches {
			if strings.Contains(p.body, "supportsTools") {
				out = append(out, p.body)
			}
		}
		return out
	}

	// Successful probe: supportsTools is restored to true before the probe and stays
	// true; the row ends state ok.
	patches = nil
	probeStatus = 200
	a := newApp()
	a.reprobeOwned("tok")
	if st := a.st.Models["google/gm-1"]; st.State != "ok" {
		t.Errorf("after successful reprobe state = %+v, want state ok", st)
	}
	if flips := supportsToolsFlips(); len(flips) != 1 || !strings.Contains(flips[0], `"supportsTools":true`) {
		t.Errorf("ok supportsTools PATCHes = %v, want a single true flip", flips)
	}

	// Retry outcome: supportsTools is flipped back to false after the probe, so the
	// last supportsTools PATCH is false.
	patches = nil
	probeStatus = 500
	a = newApp()
	a.reprobeOwned("tok")
	if flips := supportsToolsFlips(); len(flips) != 2 ||
		!strings.Contains(flips[0], `"supportsTools":true`) || !strings.Contains(flips[1], `"supportsTools":false`) {
		t.Errorf("retry supportsTools PATCHes = %v, want a true flip then a false flip", flips)
	}
}

// TestReprobeOwnedNilCandidates guards the US-003 hourly retry wake: main() runs
// reprobeOwned without fetchFeeds, so a.candidates is nil and wantTools must fall back
// to the row's own supportsTools flag. A due owned retry row is still woken and probed
// (a tools row keeps getting its full /v1 tool probe), while a not-yet-due row is left
// alone.
func TestReprobeOwnedNilCandidates(t *testing.T) {
	var v1Probes int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" && r.URL.Path == "/v1/chat/completions" {
			v1Probes++
			var probe struct {
				Model string `json:"model"`
			}
			if err := json.NewDecoder(r.Body).Decode(&probe); err != nil {
				t.Errorf("unmarshaling /v1 probe: %v", err)
			}
			// The gateway echoes the pinned route member as platform/modelId.
			w.Header().Set("X-Routed-Via", "google/"+strings.TrimPrefix(probe.Model, "google:"))
			fmt.Fprint(w, `{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{"id":"1","function":{"name":"edit"}}]}}]}`)
			return
		}
		fmt.Fprint(w, `{"success":true}`)
	}))
	defer srv.Close()

	dir := t.TempDir()
	apiKey := filepath.Join(dir, "api-key")
	if err := os.WriteFile(apiKey, []byte("client-key\n"), 0o600); err != nil {
		t.Fatalf("writing api-key: %v", err)
	}
	mk := func(rowTools bool, until int64) *app {
		row := modelRow{ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: true, SupportsTools: rowTools}
		a := &app{base: srv.URL, apply: true, client: srv.Client(), now: time.Now().Unix(), apiKey: apiKey}
		// a.candidates is intentionally nil, as in the hourly retry wake.
		a.byKey = map[string]modelRow{"google/gm-1": row}
		a.models = map[int]modelRow{7: row}
		a.st.Models = map[string]modelState{"google/gm-1": {ID: 7, Owned: true, State: "retry", Until: until}}
		return a
	}

	// Due row that advertises tools: woken with the full tool probe despite nil candidates.
	v1Probes = 0
	a := mk(true, time.Now().Unix()-3600)
	a.reprobeOwned("tok")
	if st := a.st.Models["google/gm-1"]; st.State != "ok" {
		t.Errorf("due tools row after nil-candidates reprobe = %+v, want state ok", st)
	}
	if v1Probes != 1 {
		t.Errorf("/v1 tool probes = %d, want 1 (the row's own supportsTools must carry wantTools)", v1Probes)
	}

	// Due row without tools: woken, /test only, no /v1 probe.
	v1Probes = 0
	a = mk(false, time.Now().Unix()-3600)
	a.reprobeOwned("tok")
	if st := a.st.Models["google/gm-1"]; st.State != "ok" {
		t.Errorf("due non-tools row after nil-candidates reprobe = %+v, want state ok", st)
	}
	if v1Probes != 0 {
		t.Errorf("non-tools row triggered %d /v1 probes, want 0", v1Probes)
	}

	// A not-yet-due row (future until, no force) is not woken by the hourly pass.
	v1Probes = 0
	a = mk(true, time.Now().Unix()+3600)
	a.reprobeOwned("tok")
	if st := a.st.Models["google/gm-1"]; st.State != "retry" {
		t.Errorf("not-due row after reprobe = %+v, want untouched retry", st)
	}
	if v1Probes != 0 {
		t.Errorf("not-due row triggered %d /v1 probes, want 0", v1Probes)
	}
}

// TestFilterQuality drives filterQuality against a stub gateway: only the Small row on an
// allowed platform is disabled with PATCH {"enabled": false} and marked FilteredBySync;
// a Large control row, a disallowed platform, an already-disabled row and a manual UI
// re-enable stay untouched. A dry run plans without PATCHing, a failed PATCH logs one
// error and leaves FilteredBySync unset.
func TestFilterQuality(t *testing.T) {
	var patches []string
	failPatch := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "PATCH" {
			b, _ := io.ReadAll(r.Body)
			patches = append(patches, r.URL.Path+" "+string(b))
			if failPatch {
				w.WriteHeader(500)
				fmt.Fprint(w, `{"error":{"message":"boom"}}`)
				return
			}
		}
		fmt.Fprint(w, `{"ok":true}`)
	}))
	defer srv.Close()

	newApp := func(apply, fail bool) *app {
		patches, failPatch = nil, fail
		a := &app{base: srv.URL, apply: apply, client: srv.Client(),
			allowed: map[string]bool{"google": true},
			models: map[int]modelRow{
				1: {ID: 1, Platform: "google", ModelId: "small", Enabled: true, SizeLabel: "Small"},
				2: {ID: 2, Platform: "google", ModelId: "large", Enabled: true, SizeLabel: "Large"},
				3: {ID: 3, Platform: "zhipu", ModelId: "zp-small", Enabled: true, SizeLabel: "Small"},
				4: {ID: 4, Platform: "google", ModelId: "manual", Enabled: true, SizeLabel: "Small"},
				5: {ID: 5, Platform: "google", ModelId: "off", Enabled: false, SizeLabel: "Small"},
			}}
		a.st.Models = map[string]modelState{
			"google/small": {ID: 1, Owned: true}, "google/large": {ID: 2, Owned: true},
			"zhipu/zp-small": {ID: 3, Owned: true}, "google/manual": {ID: 4, Owned: true, FilteredBySync: true},
			"google/off": {ID: 5, Owned: true},
		}
		return a
	}

	a := newApp(true, false)
	a.filterQuality("tok")
	if len(patches) != 1 || patches[0] != `/api/models/1 {"enabled":false}` || !a.changed {
		t.Fatalf("PATCHes = %v changed=%v, want only {\"enabled\":false} on /api/models/1", patches, a.changed)
	}
	wantFiltered := map[string]bool{"google/small": true, "google/manual": true,
		"google/large": false, "zhipu/zp-small": false, "google/off": false} // manual keeps its flag
	for k, want := range wantFiltered {
		if got := a.st.Models[k].FilteredBySync; got != want {
			t.Errorf("%s FilteredBySync = %v, want %v", k, got, want)
		}
	}

	dry := newApp(false, false)
	dry.filterQuality("tok")
	if len(patches) != 0 || dry.st.Models["google/small"].FilteredBySync ||
		!strings.Contains(strings.Join(dry.log, "|"), "planned: quality filter google/small (#1) -> enabled=false") {
		t.Errorf("dry run patches = %v state = %+v log = %v, want a planned line, no PATCH, no FilteredBySync", patches, dry.st.Models["google/small"], dry.log)
	}

	erred := newApp(true, true)
	erred.filterQuality("tok")
	if len(patches) != 1 || erred.errs != 1 || erred.st.Models["google/small"].FilteredBySync {
		t.Errorf("failed disable patches = %v errs = %d state = %+v, want 1 attempt, 1 error, FilteredBySync unset", patches, erred.errs, erred.st.Models["google/small"])
	}
}

// TestReprobeOwnedSkipsFilteredBySync guards that reprobeOwned leaves an owned "retry"
// row that filterQuality disabled untouched, while an identical unfiltered row is still
// re-enabled.
func TestReprobeOwnedSkipsFilteredBySync(t *testing.T) {
	var patches []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "PATCH" {
			b, _ := io.ReadAll(r.Body)
			patches = append(patches, string(b))
		}
		fmt.Fprint(w, `{"success":true}`) // the model test succeeds, so record(outOK) runs
	}))
	defer srv.Close()

	mk := func(filtered bool) *app {
		row := modelRow{ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: false}
		a := &app{base: srv.URL, apply: true, client: srv.Client(),
			models: map[int]modelRow{7: {ID: 7, Platform: "google", ModelId: "gm-1", Source: "custom", Enabled: true}},
			byKey:  map[string]modelRow{"google/gm-1": row}}
		a.st.Models = map[string]modelState{"google/gm-1": {ID: 7, Owned: true, State: "retry", FilteredBySync: filtered}}
		return a
	}

	a := mk(false) // control: an unfiltered retry row is re-enabled with both flags
	a.reprobeOwned("tok")
	if len(patches) != 1 || !strings.Contains(patches[0], `"enabled":true`) || !strings.Contains(patches[0], `"fallbackEnabled":true`) {
		t.Errorf("unfiltered reprobe PATCHes = %v, want one enabled+fallbackEnabled re-enable", patches)
	}

	patches = nil
	b := mk(true) // a filterQuality-disabled row is skipped: no PATCH, state untouched
	b.reprobeOwned("tok")
	if st := b.st.Models["google/gm-1"]; len(patches) != 0 || !st.FilteredBySync || st.State != "retry" {
		t.Errorf("filtered reprobe patches = %v state = %+v, want no PATCH and an untouched retry", patches, st)
	}
}

// TestFlushOnFail verifies state.json is written when a.apply && a.changed and not
// created when !a.changed.
func TestFlushOnFail(t *testing.T) {
	t.Run("apply and changed writes state.json", func(t *testing.T) {
		dir := t.TempDir()
		a := &app{
			apply:    true,
			changed:  true,
			stateDir: dir,
			st:       state{Models: map[string]modelState{"google/gm-1": {ID: 10, Owned: true}}},
		}
		a.failFn = func(err error) {}
		a.fail(fmt.Errorf("test error"))

		statePath := filepath.Join(dir, "state.json")
		b, err := os.ReadFile(statePath)
		if err != nil {
			t.Fatalf("state.json was not created on fail: %v", err)
		}
		var st state
		if json.Unmarshal(b, &st) != nil || st.Models["google/gm-1"].ID != 10 {
			t.Errorf("state.json content = %s, want model google/gm-1 with ID 10", string(b))
		}
	})

	t.Run("apply and not changed does not write state.json", func(t *testing.T) {
		dir := t.TempDir()
		a := &app{
			apply:    true,
			changed:  false,
			stateDir: dir,
			st:       state{Models: map[string]modelState{"google/gm-1": {ID: 10, Owned: true}}},
		}
		a.failFn = func(err error) {}
		a.fail(fmt.Errorf("test error"))

		statePath := filepath.Join(dir, "state.json")
		if _, err := os.Stat(statePath); !os.IsNotExist(err) {
			t.Errorf("state.json was created when changed=false")
		}
	})

	t.Run("dry run and changed does not write state.json", func(t *testing.T) {
		dir := t.TempDir()
		a := &app{
			apply:    false,
			changed:  true,
			stateDir: dir,
			st:       state{Models: map[string]modelState{"google/gm-1": {ID: 10, Owned: true}}},
		}
		a.failFn = func(err error) {}
		a.fail(fmt.Errorf("test error"))

		statePath := filepath.Join(dir, "state.json")
		if _, err := os.Stat(statePath); !os.IsNotExist(err) {
			t.Errorf("state.json was created during dry run")
		}
	})
}
