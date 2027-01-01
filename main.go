// Command models-sync reconciles the gateway's model rows with the free-tier feeds:
// adding missing models, handing over rows the catalog now owns, and fixing stale
// capability metadata. Stdlib-only with no pending/journal files; probes run
// sequentially.
//
// Why live probes: the catalog feed lags ~30 days behind releases and some entries
// carry incomplete supportsTools/contextWindow. Capability flags are only trusted
// after a real tool call (or its refusal) proves them.
//
// Why handed-over rows are safe to delete: POST /api/premium/sync skips applyCatalog
// when version/tier are unchanged, so a handed-over model returns as 'catalog' on the
// next gateway start via reapplyCachedCatalog().
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	userAgent     = "models-sync/1.0"
	adminEmail    = "admin@example.com"
	feedTimeout   = 30 * time.Second
	probeTimeout  = 25 * time.Second
	testTimeout   = 50 * time.Second
	feedOR        = "https://openrouter.ai/api/v1/models"
	feedFreeLLM   = "https://raw.githubusercontent.com/nejib1/Free-LLM/refs/heads/main/data/providers.json"
	feedModelsDev = "https://models.dev/api.json"
)

type state struct {
	LastSyncMs int64                 `json:"lastSyncMs"`
	Models     map[string]modelState `json:"models"`
}
type modelState struct {
	ID             int    `json:"id"`
	Owned          bool   `json:"owned"`
	State          string `json:"state"`
	Until          int64  `json:"until"`
	CatalogVersion string `json:"catalogVersion"`
	RetryCount     int    `json:"retryCount,omitempty"`
	BorrowedRank   int    `json:"borrowedRank,omitempty"`
	BorrowedTier   string `json:"borrowedTier,omitempty"`
	// FilteredBySync marks rows disabled by filterQuality: a manual re-enable in
	// the UI is respected and never undone by later passes.
	FilteredBySync bool `json:"filteredBySync,omitempty"`
}

// modelRow mirrors GET /api/models. SQLite source 'user' is exposed as "custom".
// Re-enable semantics: PATCH {"enabled": false} clears models.enabled,
// fallback_config.enabled, and profile_models.enabled together, while PATCH
// {"enabled": true} alone leaves the model out of auto routing (active profile
// only), so re-enables MUST send {"enabled": true, "fallbackEnabled": true}.
type modelRow struct {
	ID               int    `json:"id"`
	Platform         string `json:"platform"`
	ModelId          string `json:"modelId"`
	Source           string `json:"source"`
	Enabled          bool   `json:"enabled"`
	FallbackEnabled  bool   `json:"fallbackEnabled"`
	SupportsTools    bool   `json:"supportsTools"`
	ContextWindow    int    `json:"contextWindow"`
	EndpointScope    any    `json:"endpointScope"`
	IntelligenceRank int    `json:"intelligenceRank"`
	SizeLabel        string `json:"sizeLabel"`
}

type candidate struct {
	Platform       string
	ModelId        string
	DisplayName    string
	ContextWindow  int
	SupportsVision bool
	SupportsTools  bool
}

type outcome int

const (
	outRetry outcome = iota
	outNoTools
	outDead
	outOK
)

// app is a single run: connection settings, the gateway snapshot read at startup,
// the candidate pool, and the change log that ends up in latest.log.
type app struct {
	base      string
	container string
	apply     bool
	force     bool
	stateDir  string
	adminPass string
	apiKey    string
	now       int64
	client    *http.Client
	// run-wide gateway snapshot
	lastSyncMs  int64
	appliedVer  string
	appliedTier string
	lastError   string
	uptimeS     int64
	allowed     map[string]bool
	catalogDoc  appliedCatalog
	candidates  map[string]candidate
	models      map[int]modelRow
	byKey       map[string]modelRow
	st          state
	log         []string
	addedKeys   []string
	errs        int
	changed     bool
	failFn      func(error) // test hook; nil defaults to the os.Exit fail below
}

type appliedCatalog struct {
	Models []struct {
		Platform string `json:"platform"`
		ModelId  string `json:"modelId"`
		Enabled  *bool  `json:"enabled"`
	} `json:"models"`
}

// --- HTTP -----------------------------------------------------------------

// req sends a request with a.client and returns the status, body, and any transport
// or encoding error.
func (a *app) req(method, path, token string, body any) (*http.Response, []byte, error) {
	return a.reqWith(a.client, method, path, token, body)
}

// reqWith is req over an explicit client, so a probe can use its own longer timeout
// without mutating the run-wide client.
func (a *app) reqWith(cli *http.Client, method, path, token string, body any) (*http.Response, []byte, error) {
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, nil, fmt.Errorf("%s %s: encoding request body: %w", method, path, err)
		}
		rd = bytes.NewReader(b)
	}
	r, err := http.NewRequest(method, a.base+path, rd)
	if err != nil {
		return nil, nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	if body != nil {
		r.Header.Set("Content-Type", "application/json")
	}
	r.Header.Set("User-Agent", userAgent)
	if token != "" {
		r.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := cli.Do(r)
	if err != nil {
		return nil, nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	b, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if closeErr := resp.Body.Close(); closeErr != nil && readErr == nil {
		readErr = closeErr
	}
	if readErr != nil {
		return resp, b, fmt.Errorf("%s %s: reading response body: %w", method, path, readErr)
	}
	return resp, b, nil
}

// api is a request that fails the run on a transport error or a non-2xx reply
// (admin API, probes).
func (a *app) api(method, path, token string, body any) ([]byte, error) {
	resp, b, err := a.req(method, path, token, body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 && resp.StatusCode != 201 {
		return nil, fmt.Errorf("%s %s: HTTP %d: %s", method, path, resp.StatusCode, errMsg(b))
	}
	return b, nil
}

// errMsg extracts the truncated .error.message // .message from a failure body.
func errMsg(b []byte) string {
	var m struct {
		Error   *struct{ Message string } `json:"error"`
		Message string                    `json:"message"`
	}
	if json.Unmarshal(b, &m) == nil && m.Error != nil && m.Error.Message != "" {
		return m.Error.Message
	}
	return m.Message
}

// testErrMsg extracts the .error string field from a POST /api/models/:id/test
// failure body (which is a string, not an object), falling back to errMsg when
// error is missing/object-shaped or the body is invalid. Trimmed to 200 runes,
// never splitting mid-rune.
func testErrMsg(b []byte) string {
	var m struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(b, &m) == nil && m.Error != "" {
		return trimRunes(m.Error, 200)
	}
	return errMsg(b)
}

func trimRunes(s string, max int) string {
	r := []rune(s)
	if len(r) > max {
		return string(r[:max])
	}
	return s
}

// --- state file I/O ---------------------------------------------------------

func (a *app) writeState() error {
	if err := os.MkdirAll(a.stateDir, 0o700); err != nil {
		return fmt.Errorf("state dir %s: %w", a.stateDir, err)
	}
	b, err := json.MarshalIndent(a.st, "", "  ")
	if err != nil {
		return fmt.Errorf("encoding state: %w", err)
	}
	if err := writeFileAtomic(a.stateDir, ".st-*", "state.json", string(b)+"\n"); err != nil {
		return fmt.Errorf("writing state.json: %w", err)
	}
	return nil
}

func (a *app) writeLog() error {
	if len(a.log) == 0 {
		a.log = []string{"run complete: no changes"}
	}
	hdr := fmt.Sprintf("run at %s (force=%v)\ncatalog: version=%s tier=%s lastSyncMs=%d lastError=%s\n",
		time.Now().UTC().Format(time.RFC3339), a.force, a.appliedVer, a.appliedTier, a.lastSyncMs, a.lastError)
	if err := os.MkdirAll(a.stateDir, 0o700); err != nil {
		return fmt.Errorf("state dir %s: %w", a.stateDir, err)
	}
	if err := writeFileAtomic(a.stateDir, ".lg-*", "latest.log", hdr+strings.Join(a.log, "\n")); err != nil {
		return fmt.Errorf("writing latest.log: %w", err)
	}
	return nil
}

// writeFileAtomic writes text to a temporary file in dir and renames it over dst,
// so a crash never leaves a half-written state or log file behind.
func writeFileAtomic(dir, pattern, dst, text string) error {
	f, err := os.CreateTemp(dir, pattern)
	if err != nil {
		return err
	}
	tmp := f.Name()
	if err := f.Chmod(0o600); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if _, err := f.WriteString(text); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, filepath.Join(dir, dst)); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

// --- pure rules -------------------------------------------------------------

// classifyModelTest maps a POST /api/models/:id/test body to a decision. The six
// permanent substrings are the gateway's own diagnosis that the model itself is
// unreachable; anything else is transient.
func classifyModelTest(b []byte) (outcome, bool) {
	var m struct {
		Success bool   `json:"success"`
		Error   string `json:"error"`
		Reason  string `json:"reason"`
	}
	if json.Unmarshal(b, &m) != nil {
		return outRetry, false
	}
	countable := true
	switch m.Reason {
	case "no_key", "unavailable", "paused", "rate_limited":
		countable = false
	}
	if m.Success {
		return outOK, countable
	}
	low := strings.ToLower(m.Error)
	for _, sub := range []string{"模型不存在", "does not have config", "is not allowed to access", "not found for account", "use the decision endpoint", "free model training"} {
		if strings.Contains(low, sub) {
			return outDead, countable
		}
	}
	return outRetry, countable
}

// classifyToolProbe classifies a /v1/chat/completions response. Non-200/400 statuses
// are always "retry" (never evidence of tool support), before checking X-Routed-Via.
// Status 400 is "no_tools" only when the body mentions a tool/function; anything else
// is "retry". Status 200 is "ok" when any tool was called (read or edit); a text-only
// reply is "no_tools" and a length-truncated one "retry". The bool reports whether a
// "retry" should count toward row retirement.
func classifyToolProbe(status int, b []byte, routed, want string) (outcome, bool) {
	if status != 200 && status != 400 {
		if status >= 500 && status <= 599 || status == 0 {
			return outRetry, true
		}
		return outRetry, false
	}
	if !strings.EqualFold(strings.TrimSpace(routed), want) {
		// A routed-mismatch reply is the wrong backend, not evidence the model is dead:
		// it must not count toward the 3-strike retirement.
		return outRetry, false
	}
	if status == 400 {
		low := strings.ToLower(errMsg(b))
		if strings.Contains(low, "tool") || strings.Contains(low, "function") {
			return outNoTools, false
		}
		return outRetry, false
	}
	var m struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ToolCalls []struct {
					Function struct {
						Name string `json:"name"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(b, &m) != nil || len(m.Choices) == 0 {
		return outRetry, false
	}
	ch := m.Choices[0]
	for _, tc := range ch.Message.ToolCalls {
		if tc.Function.Name != "" {
			return outOK, false
		}
	}
	if ch.FinishReason == "length" {
		return outRetry, false
	}
	return outNoTools, false
}

// shouldProbe applies the state "until" cooldown; force bypasses it. A stale
// no_tools result is re-probed when the catalog version moved on.
func shouldProbe(now int64, force bool, st modelState, appliedVer string, wantTools, reProbeNoTools bool) bool {
	if force {
		return true
	}
	if st.Until != 0 && now < st.Until {
		return false
	}
	if reProbeNoTools && st.State == "no_tools" && st.CatalogVersion != appliedVer {
		return true
	}
	return wantTools || st.State == "retry" || st.State == "dead"
}

// hasDueRetries reports whether any owned row is sitting in "retry" with its 24h
// cooldown already expired (force=false, so a future until still blocks). The hourly
// scheduler uses this to wake due rows when the catalog stamp did not advance.
func hasDueRetries(now int64, st state) bool {
	for _, m := range st.Models {
		if m.Owned && m.State == "retry" && shouldProbe(now, false, m, "", false, false) {
			return true
		}
	}
	return false
}

// mdProvider / mdModel decode the fields models.dev/api.json carries per model.
// That feed keys provider ids directly at the top level of the document; there is
// no "providers" wrapper object.
type mdProvider struct {
	Models map[string]mdModel `json:"models"`
}

type mdModel struct {
	Name       string `json:"name"`
	ToolCall   bool   `json:"tool_call"`
	Attachment bool   `json:"attachment"`
	Modalities struct {
		Input []string `json:"input"`
	} `json:"modalities"`
	Limit struct {
		Context int `json:"context"`
	} `json:"limit"`
}

// Feed ids are not always the gateway's platform ids: the models.dev provider behind
// the gateway's "radeon" host is "amd" (AMD Token Factory). Zhipu candidates come only
// from the z.ai console (api.z.ai), i.e. the "z-ai" slug and the "zai" models.dev
// entry; the open.bigmodel.cn console ("zhipu-bigmodel"/"zhipuai") has no key here, so
// pooling it would only add rows we can never reach.
var provSlugs = map[string][]string{
	"google": {"google-ai-studio"}, "cloudflare": {"cloudflare-workers-ai"},
	"zhipu": {"z-ai"}, "nvidia": {"nvidia-nim"}, "radeon": {"amd-radeon-cloud-china"},
}

var mdKeys = map[string][]string{
	"google": {"google"}, "cloudflare": {"cloudflare-workers-ai"},
	"zhipu": {"zai"}, "nvidia": {"nvidia"}, "radeon": {"amd"},
}

// buildCandidates builds the candidate pool from the three feeds for the platforms
// that have an enabled key. OpenRouter keeps only ":free" ids, skipping "~"-routes;
// the other 5 come from Free-LLM provider slugs enriched by models.dev metadata.
// contextWindow is the smallest positive value across the contributing feeds.
func buildCandidates(orData, provData, mdData []byte, allowed map[string]bool) ([]candidate, error) {
	var md map[string]mdProvider
	if err := json.Unmarshal(mdData, &md); err != nil {
		return nil, fmt.Errorf("models.dev feed did not parse: %w", err)
	}

	byKey := map[string]candidate{}
	add := func(pl, id, name string, ctx int, vision, tools bool) {
		if id == "" {
			return
		}
		k := pl + "/" + id
		p, ok := byKey[k]
		if !ok {
			byKey[k] = candidate{pl, id, name, ctx, vision, tools}
			return
		}
		if ctx > p.ContextWindow {
			p.ContextWindow = ctx
		}
		p.SupportsVision = p.SupportsVision || vision
		p.SupportsTools = p.SupportsTools || tools
		byKey[k] = p
	}

	if allowed["openrouter"] {
		var or struct {
			Data []struct {
				ID              string   `json:"id"`
				Name            string   `json:"name"`
				ContextLength   int      `json:"context_length"`
				SupportedParams []string `json:"supported_parameters"`
				Architecture    struct {
					InputModalities []string `json:"input_modalities"`
				} `json:"architecture"`
			} `json:"data"`
		}
		if err := json.Unmarshal(orData, &or); err != nil {
			return nil, fmt.Errorf("OpenRouter feed did not parse: %w", err)
		}
		for _, m := range or.Data {
			if !strings.HasSuffix(m.ID, ":free") || strings.HasPrefix(m.ID, "~") {
				continue
			}
			add("openrouter", m.ID, firstNonEmpty(m.Name, m.ID), m.ContextLength,
				hasImage(m.Architecture.InputModalities), hasParam(m.SupportedParams, "tools"))
		}
	}

	bad := map[string]bool{"image": true, "audio": true, "speech": true, "tts": true, "stt": true, "asr": true, "embedding": true, "embeddings": true, "rerank": true, "video": true, "moderation": true, "transcription": true, "ocr": true}
	var prov struct {
		Providers []struct {
			Slug   string `json:"slug"`
			Models []struct {
				ID     string `json:"id"`
				Name   string `json:"name"`
				Kind   string `json:"kind"`
				Vision bool   `json:"vision"`
				CT     any    `json:"context_tokens"`
			} `json:"models"`
		} `json:"providers"`
	}
	if err := json.Unmarshal(provData, &prov); err != nil {
		return nil, fmt.Errorf("Free-LLM providers feed did not parse: %w", err)
	}

	for pl, slugs := range provSlugs {
		if !allowed[pl] {
			continue
		}
		slugSet := map[string]bool{}
		for _, s := range slugs {
			slugSet[s] = true
		}
		// models.dev metadata for this platform's provider keys only, so a model the
		// gateway cannot reach never borrows another console's flags.
		meta := map[string]mdModel{}
		for _, pk := range mdKeys[pl] {
			if pr, ok := md[pk]; ok {
				for id, m := range pr.Models {
					meta[id] = m
				}
			}
		}
		for _, pd := range prov.Providers {
			if !slugSet[pd.Slug] {
				continue
			}
			for _, m := range pd.Models {
				if bad[m.Kind] || m.ID == "" {
					continue
				}
				info := meta[m.ID]
				ctx := 0
				if n, ok := m.CT.(float64); ok && n > 0 {
					ctx = int(n)
				}
				if n := info.Limit.Context; n > 0 && (ctx == 0 || n < ctx) {
					ctx = n
				}
				add(pl, m.ID, firstNonEmpty(info.Name, m.Name), ctx,
					hasImage(info.Modalities.Input) || info.Attachment || m.Vision, info.ToolCall)
			}
		}
	}
	out := make([]candidate, 0, len(byKey))
	for _, v := range byKey {
		out = append(out, v)
	}
	return out, nil
}

func hasImage(modalities []string) bool {
	for _, m := range modalities {
		if m == "image" {
			return true
		}
	}
	return false
}

func hasParam(params []string, want string) bool {
	for _, p := range params {
		if p == want {
			return true
		}
	}
	return false
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// The router computes I = tier*1000 - 31*sqrt(rank), so sizeLabel dominates
// intelligenceRank (Medium->Large = +1000 vs 89->50 ≈ +73). Borrow both together
// from one catalog row; never borrow speedRank (provider-specific).

// normalizeModelID canonicalizes a model id for catalog matching: lowercase, strip
// any :free suffix, and drop vendor/org path prefixes (@cf/…/, google/, z-ai/,
// nvidia/, radeon/, openrouter/, …) so both sides reduce to the bare model name.
func normalizeModelID(id string) string {
	n := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(id), ":free"))
	if i := strings.LastIndexByte(n, '/'); i >= 0 {
		n = n[i+1:]
	}
	return n
}

// minorMatch reports whether removing a single `.digits` minor-version segment from
// one side leaves the other, while keeping everything else identical
// (deepseek-v4.1-flash <-> deepseek-v4-flash). It is strict: the whole remainder
// must be equal, so qwen3.6-27b vs qwen3.8-27b and gemini-3.5-flash vs
// gemini-3.8-flash do not match (their other digit differs too).
func minorMatch(a, b string) bool {
	if a == b {
		return true
	}
	return stripOneMinor(a) == b || stripOneMinor(b) == a
}

// stripOneMinor removes a single `.` followed by one or more digits from s, if one
// exists, returning the variant without it (otherwise s unchanged).
func stripOneMinor(s string) string {
	for i := 0; i < len(s); i++ {
		if s[i] != '.' || i+1 >= len(s) {
			continue
		}
		j := i + 1
		for j < len(s) && s[j] >= '0' && s[j] <= '9' {
			j++
		}
		if j > i+1 {
			return s[:i] + s[j:]
		}
	}
	return s
}

// allowableCatalogRow gates which catalog rows can be borrowed from: only the
// catalog source, a known sizeLabel tier, a sane intelligenceRank (0<r<200), and
// not a finetune suffix variant.
func allowableCatalogRow(row modelRow) bool {
	if row.Source != "catalog" || row.IntelligenceRank <= 0 || row.IntelligenceRank >= 200 {
		return false
	}
	switch row.SizeLabel {
	case "Frontier", "Large", "Medium", "Small":
	default:
		return false
	}
	n := normalizeModelID(row.ModelId)
	for _, suf := range []string{"chimerax", "heretic", "gutenberg", "swift", "omnimerge", "mopd", "arliai"} {
		if strings.HasSuffix(n, "-"+suf) {
			return false
		}
	}
	return true
}

// resolveCatalogRank finds a catalog row whose intelligenceRank/sizeLabel a
// source=user model can borrow. Match order is (a) an exact normalized match,
// preferring the highest tier then the lowest intelligenceRank; (b) only if there
// is no exact match, a strict X.y <-> X minor-version match (dropping/adding the
// .digits minor while the rest stays identical); else (0, "", false).
func resolveCatalogRank(modelID string, catalog map[int]modelRow) (int, string, bool) {
	cand := normalizeModelID(modelID)
	if cand == "" {
		return 0, "", false
	}
	bestRank, bestTier, bestScore, found := -1, "", 0, false
	tierScore := map[string]int{"Frontier": 4, "Large": 3, "Medium": 2, "Small": 1}
	better := func(tier string, rank int) bool {
		score := tierScore[tier]
		// Keep the highest tier; among equal tiers the lowest rank wins.
		return !found || score > bestScore || (score == bestScore && rank < bestRank)
	}
	for _, row := range catalog {
		if !allowableCatalogRow(row) {
			continue
		}
		if normalizeModelID(row.ModelId) == cand && better(row.SizeLabel, row.IntelligenceRank) {
			found, bestTier, bestRank, bestScore = true, row.SizeLabel, row.IntelligenceRank, tierScore[row.SizeLabel]
		}
	}
	if found {
		return bestRank, bestTier, true
	}
	for _, row := range catalog {
		if !allowableCatalogRow(row) {
			continue
		}
		if minorMatch(normalizeModelID(row.ModelId), cand) && better(row.SizeLabel, row.IntelligenceRank) {
			found, bestTier, bestRank, bestScore = true, row.SizeLabel, row.IntelligenceRank, tierScore[row.SizeLabel]
		}
	}
	if found {
		return bestRank, bestTier, true
	}
	return 0, "", false
}

// --- gateway steps ----------------------------------------------------------

func (a *app) login() (string, error) {
	pw, err := os.ReadFile(a.adminPass)
	if err != nil {
		return "", err
	}
	b, err := a.api("POST", "/api/auth/login", "", map[string]string{"email": adminEmail, "password": strings.TrimRight(string(pw), "\n")})
	if err != nil {
		return "", err
	}
	var m struct {
		Token string `json:"token"`
	}
	if json.Unmarshal(b, &m) != nil || m.Token == "" {
		return "", errors.New("login response has no token")
	}
	return m.Token, nil
}

func (a *app) readPremium(token string) error {
	b, err := a.api("GET", "/api/premium", token, nil)
	if err != nil {
		return err
	}
	var m struct {
		Catalog struct {
			LastSyncMs     int64  `json:"lastSyncMs"`
			AppliedVersion string `json:"appliedVersion"`
			AppliedTier    string `json:"appliedTier"`
			LastError      string `json:"lastError"`
		} `json:"catalog"`
	}
	if json.Unmarshal(b, &m) != nil {
		return errors.New("premium has no catalog object")
	}
	a.lastSyncMs, a.appliedVer, a.appliedTier, a.lastError = m.Catalog.LastSyncMs, m.Catalog.AppliedVersion, m.Catalog.AppliedTier, m.Catalog.LastError
	return nil
}

func (a *app) readLivez(token string) error {
	b, err := a.api("GET", "/livez", token, nil)
	if err != nil {
		return err
	}
	// uptime_s is only missing when the key is absent; 0s right after boot is valid.
	var m struct {
		UptimeS *int64 `json:"uptime_s"`
	}
	if json.Unmarshal(b, &m) != nil || m.UptimeS == nil {
		return errors.New("livez reports no uptime_s")
	}
	a.uptimeS = *m.UptimeS
	return nil
}

// readAllowedPlatforms derives platforms with an enabled key among the 6 covered.
func (a *app) readAllowedPlatforms(token string) error {
	b, err := a.api("GET", "/api/keys", token, nil)
	if err != nil {
		return err
	}
	var keys []struct {
		Platform string `json:"platform"`
		Enabled  bool   `json:"enabled"`
	}
	if json.Unmarshal(b, &keys) != nil {
		return errors.New("keys response did not parse")
	}
	covered := map[string]bool{"openrouter": true}
	for p := range provSlugs {
		covered[p] = true
	}
	a.allowed = map[string]bool{}
	for _, k := range keys {
		if k.Enabled && covered[k.Platform] {
			a.allowed[k.Platform] = true
		}
	}
	if len(a.allowed) == 0 {
		return errors.New("no enabled key on a platform these feeds cover")
	}
	return nil
}

// readAppliedCatalog reads settings.catalog_applied_json read-only from SQLite,
// since the gateway does not serve that document over HTTP. It requires --container.
func (a *app) readAppliedCatalog() error {
	if a.container == "" {
		return errors.New("--container is required to read the applied catalog")
	}
	cmd := exec.Command("docker", "exec", a.container, "node", "-e",
		"const db=require('/app/node_modules/better-sqlite3')('/app/server/data/freeapi.db',{readonly:true}); const row=db.prepare(\"SELECT value FROM settings WHERE key='catalog_applied_json'\").get(); console.log(row?row.value:'{}');")
	out, err := cmd.Output()
	if err != nil {
		return err
	}
	if json.Unmarshal(out, &a.catalogDoc) != nil {
		return errors.New("catalog_applied_json did not parse as a JSON object")
	}
	return nil
}

// fetchFeeds pulls the three feeds and builds the candidate pool. Fail-closed on any.
func (a *app) fetchFeeds() error {
	type fd struct{ name, url string }
	feeds := []fd{{"openrouter", feedOR}, {"Free-LLM", feedFreeLLM}, {"models.dev", feedModelsDev}}
	var wg sync.WaitGroup
	res := make([][]byte, len(feeds))
	errs := make([]error, len(feeds))
	for i, f := range feeds {
		wg.Add(1)
		go func(i int, f fd) {
			defer wg.Done()
			req, err := http.NewRequest("GET", f.url, nil)
			if err != nil {
				errs[i] = err
				return
			}
			req.Header.Set("User-Agent", userAgent)
			r, err := a.client.Do(req)
			if err != nil {
				errs[i] = err
				return
			}
			defer r.Body.Close()
			b, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
			if err != nil {
				errs[i] = fmt.Errorf("reading body: %w", err)
				return
			}
			if r.StatusCode != 200 {
				errs[i] = fmt.Errorf("HTTP %d", r.StatusCode)
				return
			}
			res[i] = b
		}(i, f)
	}
	wg.Wait()
	for i, f := range feeds {
		if errs[i] != nil {
			return fmt.Errorf("%s feed failed: %w", f.name, errs[i])
		}
		var anyv any
		if json.Unmarshal(res[i], &anyv) != nil {
			return errors.New(f.name + " feed returned invalid JSON")
		}
	}
	a.candidates = map[string]candidate{}
	cands, err := buildCandidates(res[0], res[1], res[2], a.allowed)
	if err != nil {
		return err
	}
	for _, cd := range cands {
		a.candidates[cd.Platform+"/"+cd.ModelId] = cd
	}
	// The pool is only as wide as the enabled keys, so spell out which of the 6 covered
	// platforms it actually sourced: an empty feed shows up here instead of as silence.
	counts := map[string]int{}
	for _, cd := range a.candidates {
		counts[cd.Platform]++
	}
	lines := make([]string, 0, len(a.allowed))
	for p := range a.allowed {
		lines = append(lines, fmt.Sprintf("%s=%d", p, counts[p]))
	}
	sort.Strings(lines)
	a.log = append(a.log, fmt.Sprintf("candidate pool: %d free LLMs on %s", len(a.candidates), strings.Join(lines, " ")))
	return nil
}

func (a *app) readModels(token string) error {
	b, err := a.api("GET", "/api/models", token, nil)
	if err != nil {
		return err
	}
	var rows []modelRow
	if json.Unmarshal(b, &rows) != nil {
		return errors.New("models response did not parse")
	}
	a.models, a.byKey = map[int]modelRow{}, map[string]modelRow{}
	for _, r := range rows {
		a.models[r.ID] = r
		a.byKey[r.Platform+"/"+r.ModelId] = r
	}
	return nil
}

func (a *app) patch(token string, id int, p map[string]any) error {
	_, err := a.api("PATCH", fmt.Sprintf("/api/models/%d", id), token, p)
	return err
}

// deleteModel removes a gateway row and confirms it was not tombstoned. The gateway
// returns {"tombstoned":true} when the delete was buffered/deferred; only a hard
// delete (tombstoned=false) counts as a clean removal.
func (a *app) deleteModel(token string, id int) error {
	b, err := a.api("DELETE", fmt.Sprintf("/api/models/%d", id), token, nil)
	if err != nil {
		return err
	}
	var m struct {
		Tombstoned bool `json:"tombstoned"`
	}
	if json.Unmarshal(b, &m) != nil {
		return fmt.Errorf("delete model #%d: response did not parse", id)
	}
	if m.Tombstoned {
		return fmt.Errorf("delete model #%d: tombstoned=true (expected false)", id)
	}
	return nil
}

// applyBorrowedRank patches one source=user row's intelligenceRank/sizeLabel to the
// best-matching catalog row. A manual UI edit wins: if we previously borrowed a rank
// and the row no longer matches it, leave the row alone. Otherwise, when a catalog
// rank/tier resolves and differs from the row, log it and (only on --apply) PATCH
// both fields together and remember what we borrowed.
func (a *app) applyBorrowedRank(token, key string, id int, row modelRow, st modelState) modelState {
	if st.BorrowedRank != 0 && (row.IntelligenceRank != st.BorrowedRank || row.SizeLabel != st.BorrowedTier) {
		return st // manual UI edit: respect it, do not re-borrow
	}
	rank, tier, ok := resolveCatalogRank(row.ModelId, a.models)
	if !ok || (row.IntelligenceRank == rank && row.SizeLabel == tier) {
		return st
	}
	a.action(fmt.Sprintf("%s (#%d) borrow sizeLabel=%s intelligenceRank=%d from catalog", key, id, tier, rank))
	if !a.apply {
		return st
	}
	if err := a.patch(token, id, map[string]any{"intelligenceRank": rank, "sizeLabel": tier}); err != nil {
		a.fail(err)
	}
	st.BorrowedRank, st.BorrowedTier = rank, tier
	a.changed = true
	return st
}

// borrowOwnedRanks applies borrowed catalog rank/tier to every owned row that is
// present in the gateway snapshot.
func (a *app) borrowOwnedRanks(token string) {
	for key, st := range a.st.Models {
		if !st.Owned {
			continue
		}
		row, ok := a.byKey[key]
		if !ok {
			continue
		}
		a.st.Models[key] = a.applyBorrowedRank(token, key, row.ID, row, st)
	}
}

// filterQuality disables the cheap Small tier that dilutes pool quality. Rows on a
// platform without an enabled key, already disabled, or already filtered (a manual UI
// re-enable wins) are skipped; only a successful disable records FilteredBySync.
func (a *app) filterQuality(token string) {
	ids := make([]int, 0, len(a.models))
	for id := range a.models {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	for _, id := range ids {
		row := a.models[id]
		if row.SizeLabel != "Small" || !a.allowed[row.Platform] || !row.Enabled {
			continue
		}
		key := row.Platform + "/" + row.ModelId
		if a.st.Models[key].FilteredBySync {
			continue // manual UI re-enable: never undo it
		}
		a.action(fmt.Sprintf("quality filter %s (#%d) -> enabled=false", key, id))
		a.changed = true
		if !a.apply {
			continue
		}
		// freellmapi (routes/models.js): PATCH {"enabled": false} clears
		// models.enabled, fallback_config.enabled, and profile_models.enabled
		// across all profiles (blocking direct model-name calls too), whereas
		// PATCH {"fallbackEnabled": false} drops the model only from auto routing
		// (including auto:fast via COALESCE).
		if err := a.patch(token, row.ID, map[string]any{"enabled": false}); err != nil {
			a.errs++
			a.log = append(a.log, fmt.Sprintf("ERROR: disable %s (#%d): %v", key, id, err))
			continue
		}
		st := a.st.Models[key]
		st.FilteredBySync = true
		a.st.Models[key] = st
	}
}

// --- probes ----------------------------------------------------------------

// probeModel is the single probe helper. Owned rows first hit the DB-pinned /test
// so failover cannot hide a dead model; that admin endpoint needs the admin bearer
// token. The tool probe goes to /v1 with the unified api-key and is trusted only
// when X-Routed-Via proves the platform.
//
// Why edit + tool_choice: "auto" + 25s: models like MiMo-V2.6-Flash/flint call read
// instead of edit when they can't quite handle the task, and Qwen3.8-Flash-Next
// stalls on excessive thinking.
func (a *app) probeModel(token string, row modelRow, wantTools bool) (outcome, bool, string) {
	if row.Source == "custom" {
		// 50s for POST /api/models/%d/test (matching gateway's internal 45s MODEL_TEST_TIMEOUT_MS).
		testClient := &http.Client{Timeout: testTimeout}
		resp, b, err := a.reqWith(testClient, "POST", fmt.Sprintf("/api/models/%d/test", row.ID), token, nil)
		if err != nil {
			return outRetry, true, "model test request failed: " + err.Error()
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			if resp.StatusCode == 404 {
				return outDead, true, "HTTP 404 (no such model row)"
			}
			// 401/403/429 are the upstream refusing the key or a rate limit, not evidence
			// the model itself is gone; they must not count toward the 3-strike retirement.
			countable := !(resp.StatusCode == 401 || resp.StatusCode == 403 || resp.StatusCode == 429)
			return outRetry, countable, fmt.Sprintf("model test HTTP %d", resp.StatusCode)
		}
		o, countable := classifyModelTest(b)
		if o != outOK || !wantTools {
			if o == outOK {
				return o, countable, "reachable"
			}
			detail := testErrMsg(b)
			if detail == "" {
				detail = "no detail"
			}
			var mt struct {
				Reason string `json:"reason"`
			}
			if json.Unmarshal(b, &mt) == nil && mt.Reason != "" {
				detail = "reason=" + mt.Reason + " " + detail
			}
			return o, countable, detail
		}
	}
	if !wantTools {
		return outOK, true, "reachable, no tools probe requested"
	}
	key, err := os.ReadFile(a.apiKey)
	if err != nil {
		return outRetry, false, "cannot read api-key"
	}
	// Pin the probe to this exact row: freellmapi's resolveRequestedIdToTieredMembers
	// routes a platform:model_id literally to that provider without needing UI
	// settings, so a cross-provider failover cannot answer the probe and trigger a
	// false route-mismatch retry.
	body := map[string]any{
		"model": row.Platform + ":" + row.ModelId,
		"messages": []map[string]string{{
			"role":    "user",
			"content": "File foo.txt currently contains:\n```\nconst limit = 10;\n```\nChange limit to 20 using edit.",
		}},
		"tools": []map[string]any{
			{"type": "function", "function": map[string]any{
				"name": "read", "description": "Read a file.",
				"parameters": map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}, "required": []string{"path"}},
			}},
			{"type": "function", "function": map[string]any{
				"name": "edit", "description": "Edit a file.",
				"parameters": map[string]any{"type": "object", "properties": map[string]any{
					"path":    map[string]any{"type": "string"},
					"oldText": map[string]any{"type": "string"},
					"newText": map[string]any{"type": "string"},
				}, "required": []string{"path", "oldText", "newText"}},
			}},
		},
		"tool_choice": "auto",
		"max_tokens":  2048,
	}
	// A probe-only client keeps a slow free-tier route from being cut off early
	// without loosening the timeout of the run-wide client. 25s for /v1: models
	// stalling >25s on a trivial single-line edit stay outRetry.
	probeClient := &http.Client{Timeout: probeTimeout}
	resp, b, err := a.reqWith(probeClient, "POST", "/v1/chat/completions", strings.TrimRight(string(key), "\n"), body)
	if err != nil {
		return outRetry, true, "tool probe request failed: " + err.Error()
	}
	o, countable := classifyToolProbe(resp.StatusCode, b, resp.Header.Get("X-Routed-Via"), row.Platform+"/"+row.ModelId)
	return o, countable, fmt.Sprintf("tool probe HTTP %d X-Routed-Via=%s", resp.StatusCode, resp.Header.Get("X-Routed-Via"))
}

// --- reconciliation ---------------------------------------------------------

// action records one change in the run log. A dry run promises nothing, so its
// entries are prefixed "planned: "; an --apply run logs what it actually did.
func (a *app) action(msg string) {
	if !a.apply {
		msg = "planned: " + msg
	}
	a.log = append(a.log, msg)
}

// cleanupHandover deletes handed-over rows and marks vanished owned rows dead.
// Feed-disappeared deletions are planned first and refused wholesale (one error
// recorded, the run continues) if more than 5 would be dropped; catalog handovers
// do not count toward that limit.
func (a *app) cleanupHandover(token string) {
	var goneIDs []int
	var goneKeys []string
	for key, st := range a.st.Models {
		if !st.Owned {
			continue
		}
		row, inGw := a.byKey[key]
		if !inGw {
			st.Owned, st.State, st.Until = false, "dead", a.now+30*86400
			a.st.Models[key] = st
			a.changed = true
			a.action(key + " no longer in GET /api/models -> dead")
			continue
		}
		if row.ID != st.ID || row.Source != "custom" || stKeyPlat(key) != row.Platform || stKeyModel(key) != row.ModelId {
			continue
		}
		// Find the matching catalog row; an explicitly-disabled catalog row is skipped.
		catalogMatched, catalogEnabled := false, true
		for _, m := range a.catalogDoc.Models {
			if m.Platform == row.Platform && m.ModelId == row.ModelId {
				catalogMatched = true
				if m.Enabled != nil && !*m.Enabled {
					catalogEnabled = false
				}
				break
			}
		}
		if catalogMatched {
			if !catalogEnabled {
				continue // disabled catalog row: leave the owned row alone.
			}
			if a.apply {
				if err := a.deleteModel(token, row.ID); err != nil {
					a.fail(err)
				}
			}
			delete(a.st.Models, key)
			a.changed = true
			a.action(fmt.Sprintf("hand over %s (#%d) to the catalog", key, row.ID))
			continue
		}
		// Feed-disappeared: the platform is covered but the model is no longer in the feeds.
		if len(a.feedFor(row.Platform)) > 0 && !a.inFeeds(row) {
			goneIDs = append(goneIDs, row.ID)
			goneKeys = append(goneKeys, key)
		}
	}
	// More than 5 feed-disappeared owned rows at once smells like a degraded feed, not a
	// real mass removal. Aborting (fail) would starve patchCatalog/reprobeOwned/addMissing/
	// filterQuality while the feed is degraded, so record the error and return instead:
	// a.errs > 0 already keeps LastSyncMs from advancing, so the rows are reconsidered
	// on the next run.
	if len(goneIDs) > 5 {
		a.errs++
		a.log = append(a.log, fmt.Sprintf("ERROR: refusing to delete %d feed-disappeared owned rows (limit 5)", len(goneIDs)))
		return
	}
	for i, id := range goneIDs {
		key := goneKeys[i]
		if a.apply {
			if err := a.deleteModel(token, id); err != nil {
				a.fail(err)
			}
		}
		delete(a.st.Models, key)
		a.changed = true
		a.action(fmt.Sprintf("hand over %s (#%d) to the feed disappearance", key, id))
	}
}

func (a *app) feedFor(pl string) []candidate {
	var out []candidate
	for _, cd := range a.candidates {
		if cd.Platform == pl {
			out = append(out, cd)
		}
	}
	return out
}

func (a *app) inFeeds(row modelRow) bool {
	_, ok := a.candidates[row.Platform+"/"+row.ModelId]
	return ok
}
func stKeyPlat(k string) string  { return k[:strings.IndexByte(k, '/')] }
func stKeyModel(k string) string { return k[strings.IndexByte(k, '/')+1:] }

// patchCatalog fixes contextWindow and probes supportsTools on existing catalog rows.
func (a *app) patchCatalog(token string) {
	for id, row := range a.models {
		if row.Source != "catalog" || !isNull(row.EndpointScope) {
			continue
		}
		cd, ok := a.candidates[row.Platform+"/"+row.ModelId]
		if !ok {
			continue
		}
		if row.ContextWindow <= 0 && cd.ContextWindow > 0 {
			if a.apply {
				if err := a.patch(token, id, map[string]any{"contextWindow": cd.ContextWindow}); err != nil {
					a.fail(err)
				}
			}
			a.changed = true
			a.action(fmt.Sprintf("%s (#%d) contextWindow -> %d", row.Platform+"/"+row.ModelId, id, cd.ContextWindow))
		}
		if !row.Enabled || row.SupportsTools || !cd.SupportsTools {
			continue
		}
		key := row.Platform + "/" + row.ModelId
		if !shouldProbe(a.now, a.force, a.st.Models[key], a.appliedVer, true, false) {
			continue
		}
		a.action(fmt.Sprintf("%s (#%d) supportsTools=true, gated on a live tool probe", key, id))
		if !a.apply {
			continue
		}
		if err := a.patch(token, id, map[string]any{"supportsTools": true}); err != nil {
			a.fail(err)
		}
		o, countable, detail := a.probeModel(token, row, true)
		switch o {
		case outOK:
			a.changed = true
			a.log = append(a.log, fmt.Sprintf("PATCHED %s (#%d): supportsTools=true confirmed (%s)", key, id, detail))
			st := a.st.Models[key]
			st.State, st.Until = "ok", 0
			a.st.Models[key] = st
		default: // rollback a tools flip we could not prove
			if err := a.patch(token, id, map[string]any{"supportsTools": false}); err != nil {
				a.errs++
				a.log = append(a.log, fmt.Sprintf("ERROR: rollback %s (#%d) supportsTools=false: %v", key, id, err))
			}
			a.record(token, key, id, o, countable)
		}
	}
}

// reprobeOwned re-probes owned rows sitting in "retry" (or a stale "no_tools" that
// the catalog version moved on) and re-enables them on success. A stale no_tools row
// that the feed now advertises as tool-capable has supportsTools=false, which keeps
// the router from routing tool requests to it, so it is flipped to true before the
// probe and back to false on a retry; outNoTools is handled by record and outDead
// needs no re-flip.
func (a *app) reprobeOwned(token string) {
	for key, st := range a.st.Models {
		if !st.Owned || (st.State != "retry" && st.State != "no_tools") {
			continue
		}
		if st.FilteredBySync {
			continue // reprobeOwned must not re-enable owned rows disabled by filterQuality
		}
		row, ok := a.byKey[key]
		if !ok || row.Source != "custom" || !shouldProbe(a.now, a.force, st, a.appliedVer, false, true) {
			continue
		}
		if !row.Enabled {
			if a.apply {
				// {"enabled": true} alone leaves the model out of auto routing; a re-enable
				// must also flip fallback routing back on.
				if err := a.patch(token, row.ID, map[string]any{"enabled": true, "fallbackEnabled": true}); err != nil {
					a.fail(err)
				}
			}
			a.changed = true
		}
		if !a.apply {
			a.action(fmt.Sprintf("re-probe %s (#%d)", key, row.ID))
			continue
		}
		// The hourly retry wake skips fetchFeeds, so a.candidates is nil there (a nil-map
		// lookup yields false): fall back to the row's own supportsTools flag.
		wantTools := row.SupportsTools || a.candidates[key].SupportsTools
		// A no_tools row was left with supportsTools=false; the router may not route a
		// tool probe to a model that does not advertise tools, so restore it first. A
		// failed restore is fatal for this pass: skip the probe and leave the state
		// unchanged rather than probe a model the router cannot reach.
		flipped := wantTools && !row.SupportsTools
		if flipped {
			if err := a.patch(token, row.ID, map[string]any{"supportsTools": true}); err != nil {
				a.errs++
				a.log = append(a.log, fmt.Sprintf("ERROR: supportsTools=true %s (#%d): %v", key, row.ID, err))
				continue
			}
			a.changed = true
		}
		o, countable, detail := a.probeModel(token, row, wantTools)
		a.record(token, key, row.ID, o, countable)
		// A retry means the probe could not prove tool support, so put the row back the
		// way it was; outNoTools already PATCHes supportsTools=false in record, and an
		// outDead row is deleted so needs no re-flip.
		if o == outRetry && flipped && a.st.Models[key].Owned {
			if err := a.patch(token, row.ID, map[string]any{"supportsTools": false}); err != nil {
				a.errs++
				a.log = append(a.log, fmt.Sprintf("ERROR: supportsTools=false %s (#%d): %v", key, row.ID, err))
			}
		}
		a.log = append(a.log, fmt.Sprintf("re-probe %s (#%d): %s (%s)", key, row.ID, outName(o), detail))
	}
}

// addMissing adds free LLMs neither the gateway nor the applied catalog has.
func (a *app) addMissing(token string) {
	catalogKeys := map[string]bool{}
	for _, m := range a.catalogDoc.Models {
		catalogKeys[m.Platform+"/"+m.ModelId] = true
	}
	for key, cd := range a.candidates {
		if catalogKeys[key] {
			continue
		}
		if _, ok := a.byKey[key]; ok {
			continue
		}
		st := a.st.Models[key]
		// record(outDead) clears st.Owned, so a tombstone is recognised by state+until.
		if st.State == "dead" && a.now < st.Until && !a.force {
			continue // active dead tombstones are respected unless --force.
		}
		// shouldProbe(..., wantTools=false) intentionally skips feed models without tool support.
		if !shouldProbe(a.now, a.force, st, a.appliedVer, cd.SupportsTools, true) {
			continue
		}
		a.action(fmt.Sprintf("add %s (tools=%v)", key, cd.SupportsTools))
		if !a.apply {
			continue
		}
		// createModelSchema wants a positive int or null; 0 is rejected with HTTP 400.
		var ctxWin any
		if cd.ContextWindow > 0 {
			ctxWin = cd.ContextWindow
		}
		resp, b, err := a.req("POST", "/api/models", token, map[string]any{
			"platform": cd.Platform, "modelId": cd.ModelId, "displayName": cd.DisplayName,
			"contextWindow": ctxWin, "supportsVision": cd.SupportsVision, "supportsTools": cd.SupportsTools,
		})
		if err != nil {
			a.fail(err)
		}
		// catalog-sync may have added this row mid-pass; log a note and move on.
		if resp.StatusCode == 409 {
			a.action(fmt.Sprintf("%s skipped (409: added by catalog mid-pass)", key))
			continue
		}
		if resp.StatusCode != 200 && resp.StatusCode != 201 {
			a.fail(fmt.Errorf("POST /api/models: HTTP %d: %s", resp.StatusCode, errMsg(b)))
		}
		var created struct {
			ID int `json:"id"`
		}
		if json.Unmarshal(b, &created) != nil || created.ID == 0 {
			a.fail(errors.New("add returned no id"))
		}
		a.st.Models[key] = modelState{ID: created.ID, Owned: true, State: "retry", CatalogVersion: a.appliedVer}
		a.changed = true
		// Persist the new row now, before the probe, so an exit/crash here never
		// orphans a model the gateway already created but state.json never knew about.
		if err := a.writeState(); err != nil {
			a.fail(err)
		}
		newRow := modelRow{ID: created.ID, Platform: cd.Platform, ModelId: cd.ModelId, Source: "custom"}
		a.st.Models[key] = a.applyBorrowedRank(token, key, created.ID, newRow, a.st.Models[key])
		o, countable, detail := a.probeModel(token, newRow, cd.SupportsTools)
		a.record(token, key, created.ID, o, countable)
		a.log = append(a.log, fmt.Sprintf("added %s (#%d): %s (%s)", key, created.ID, outName(o), detail))
		if o == outOK {
			a.addedKeys = append(a.addedKeys, key)
		}
	}
}

// record applies a probe outcome to the model row and the state model entry. Every
// admin call carries the bearer token; a failing one is logged instead of ignored,
// since a row left in the wrong state misroutes traffic until the next pass.
func (a *app) record(token string, key string, id int, o outcome, countable bool) {
	st := a.st.Models[key]
	set := func(p map[string]any, what string) {
		if !a.apply {
			return
		}
		if err := a.patch(token, id, p); err != nil {
			a.errs++
			a.log = append(a.log, fmt.Sprintf("ERROR: %s %s (#%d): %v", what, key, id, err))
		}
	}
	switch o {
	case outOK:
		st.State, st.Until, st.RetryCount = "ok", 0, 0
		if st.Owned {
			if row, ok := a.models[id]; ok && !row.Enabled {
				// {"enabled": true} alone leaves the model out of auto routing; a re-enable
				// must also flip fallback routing back on.
				set(map[string]any{"enabled": true, "fallbackEnabled": true}, "enable")
			}
		}
	case outNoTools:
		st.State, st.Until, st.CatalogVersion, st.RetryCount = "no_tools", a.now+7*86400, a.appliedVer, 0
		set(map[string]any{"supportsTools": false}, "supportsTools=false")
	case outRetry:
		st.State, st.Until = "retry", a.now+24*3600
		if countable {
			st.RetryCount++
		}
		if st.Owned && st.RetryCount >= 3 {
			deleted := true
			if a.apply {
				if err := a.deleteModel(token, id); err != nil {
					a.errs++
					a.log = append(a.log, fmt.Sprintf("ERROR: delete %s (#%d): %v", key, id, err))
					deleted = false
				}
			}
			if deleted {
				st.Owned, st.State, st.Until = false, "dead", a.now+30*86400
			}
		} else if st.Owned && countable {
			// Non-countable transient errors (429, 401/403, route mismatch) are managed
			// per-key by the gateway and must not disable a working model.
			set(map[string]any{"enabled": false}, "disable")
		}
	case outDead:
		if st.Owned {
			deleted := true
			if a.apply {
				if err := a.deleteModel(token, id); err != nil {
					a.errs++
					a.log = append(a.log, fmt.Sprintf("ERROR: delete %s (#%d): %v", key, id, err))
					deleted = false
				}
			}
			if deleted {
				st.Owned, st.State, st.Until = false, "dead", a.now+30*86400
			} else {
				st.Owned, st.State, st.Until = true, "retry", a.now+24*3600
			}
		}
	}
	a.st.Models[key] = st
	a.changed = true
}

func outName(o outcome) string {
	switch o {
	case outOK:
		return "ok"
	case outNoTools:
		return "no_tools"
	case outDead:
		return "dead"
	}
	return "retry"
}

func isNull(v any) bool { return v == nil || v == "" }

// flushOnFail persists state.json before an --apply run aborts, since state.json
// must reflect prior gateway mutations (adds, deletes, PATCHes) even when a later
// step fails; without this a retry would re-apply them from stale state.
func (a *app) flushOnFail() {
	if a.apply && a.changed {
		if err := a.writeState(); err != nil {
			fmt.Fprintln(os.Stderr, "models-sync:", err)
		}
	}
}

// fail aborts the run, logging the error and exiting non-zero after applying.
func (a *app) fail(err error) {
	if a.apply {
		a.flushOnFail()
	}
	if a.failFn != nil {
		a.failFn(err)
		return
	}
	a.errs++
	a.log = append(a.log, "ERROR: "+err.Error())
	fmt.Fprintln(os.Stderr, "models-sync: ", err)
	if a.apply {
		if werr := a.writeLog(); werr != nil {
			fmt.Fprintln(os.Stderr, "models-sync: ", werr)
		}
		a.notify()
	}
	os.Exit(1)
}

// notify is best effort: a headless start has no session bus, and a failed desktop
// notification must never turn a clean run into an error. It is launched via
// systemd-run so the shell action can outlive the process.
func (a *app) notify() {
	urgency, summary, body, send := formatNotification(a.addedKeys, a.log, a.errs)
	if !send {
		return
	}
	// Ignore errors: a headless session has no D-Bus bus, and a failed notification
	// must never turn a clean run into an error.
	args := notifyArgs(urgency, summary, body, filepath.Join(a.stateDir, "latest.log"), os.Getenv("PATH"))
	exec.Command(args[0], args[1:]...).Run()
}

// notifyArgs returns the systemd-run arguments for the transient notification
// unit. PATH is passed through so notify-send is found even though the transient
// unit does not inherit the process environment.
func notifyArgs(urgency, summary, body, logPath, path string) []string {
	return []string{
		"systemd-run", "--user", "--quiet", "--collect", "--setenv=PATH=" + path,
		"--", "sh", "-c",
		"action=$(notify-send --app-name models-sync --urgency \"$1\" --action=open='Open log' \"$2\" \"$3\" || true); if [ \"$action\" = open ]; then xdg-open \"$4\" >/dev/null 2>&1 || true; fi",
		"_", urgency, summary, body, logPath,
	}
}

// formatNotification builds the desktop notification fields. It returns send=false
// (a silent no-op) unless a model was added or an error was recorded. Plain text only:
// the notification server has no body-markup or body-hyperlinks, so no HTML tags.
func formatNotification(added []string, logLines []string, errCount int) (urgency, summary, body string, send bool) {
	send = len(added) > 0 || errCount > 0
	if !send {
		return "", "", "", false
	}
	if errCount > 0 {
		urgency = "critical"
	} else {
		urgency = "normal"
	}

	firstErr := ""
	for _, l := range logLines {
		if strings.HasPrefix(l, "ERROR: ") {
			firstErr = l
			break
		}
	}
	// Trim to 160 runes, never splitting mid-rune.
	if r := []rune(firstErr); len(r) > 160 {
		firstErr = string(r[:160])
	}

	bullets := func(n int) (out []string) {
		for i, k := range added {
			if i >= n {
				break
			}
			out = append(out, "\u2022 "+k)
		}
		if len(added) > n {
			out = append(out, fmt.Sprintf("(+%d more)", len(added)-n))
		}
		return out
	}

	switch {
	case errCount > 0 && len(added) > 0:
		summary = fmt.Sprintf("Models synced (+%d, %d error", len(added), errCount)
		if errCount != 1 {
			summary += "s"
		}
		summary += ")"
		lines := []string{firstErr}
		if firstErr == "" {
			lines = nil
		}
		if len(added) > 0 {
			lines = append(lines, bullets(1)...)
		}
		body = strings.Join(lines, "\n")
	case errCount > 0:
		summary = "Models sync failed"
		body = firstErr
	default:
		summary = fmt.Sprintf("Models synced (+%d)", len(added))
		body = strings.Join(bullets(3), "\n")
	}
	return urgency, summary, body, true
}

func waitForGateway(base string) error {
	cli := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		r, err := cli.Get(base + "/api/ping")
		if err == nil {
			r.Body.Close()
			if r.StatusCode == 200 {
				return nil
			}
		}
		time.Sleep(2 * time.Second)
	}
	return errors.New("gateway did not answer /api/ping within 30s")
}

func main() {
	var apply, dryRun, force bool
	var dataDir, container string
	flag.BoolVar(&apply, "apply", false, "apply changes (default is a read-only dry run)")
	flag.BoolVar(&dryRun, "dry-run", false, "audit only; already the default, accepted for compatibility")
	flag.BoolVar(&force, "force", false, "ignore state.json cooldowns and the stamp gate")
	flag.StringVar(&dataDir, "data-dir", "", "data directory holding admin-password, api-key and models-sync state (default ${XDG_STATE_HOME:-$HOME/.local/state}/models-sync-data)")
	flag.StringVar(&container, "container", "", "gateway docker container holding the applied-catalog SQLite database")
	flag.Parse()
	if dryRun {
		apply = false
	}

	if os.Getenv("DOCKER_HOST") == "" {
		uid := os.Geteuid()
		os.Setenv("DOCKER_HOST", fmt.Sprintf("unix://%s/docker.sock", firstNonEmpty(os.Getenv("XDG_RUNTIME_DIR"), fmt.Sprintf("/run/user/%d", uid))))
	}
	if dataDir == "" {
		stateHome := os.Getenv("XDG_STATE_HOME")
		if stateHome == "" {
			home, _ := os.UserHomeDir()
			stateHome = filepath.Join(home, ".local", "state")
		}
		dataDir = filepath.Join(stateHome, "models-sync-data")
	}
	a := &app{
		base: "http://127.0.0.1:4000", apply: apply, force: force, now: time.Now().Unix(),
		client:    &http.Client{Timeout: feedTimeout},
		container: container,
		st:        state{Models: map[string]modelState{}},
	}
	a.adminPass = filepath.Join(dataDir, "admin-password")
	a.apiKey = filepath.Join(dataDir, "api-key")
	a.stateDir = filepath.Join(dataDir, "models-sync")

	if a.apply {
		if err := os.MkdirAll(a.stateDir, 0o700); err != nil {
			a.fail(fmt.Errorf("state dir %s: %v", a.stateDir, err))
		}
	}
	if b, err := os.ReadFile(filepath.Join(a.stateDir, "state.json")); err == nil {
		var st state
		if json.Unmarshal(b, &st) != nil {
			a.fail(errors.New("corrupt state.json"))
		}
		a.st = st
		if a.st.Models == nil {
			a.st.Models = map[string]modelState{}
		}
	}

	if err := waitForGateway(a.base); err != nil {
		a.fail(err)
	}
	token, err := a.login()
	if err != nil {
		a.fail(err)
	}
	if a.apply {
		if _, err := os.ReadFile(a.apiKey); err != nil {
			a.fail(fmt.Errorf("cannot read api-key file: %v", err))
		}
	}
	if err := a.readLivez(token); err != nil {
		a.fail(err)
	}
	if err := a.readPremium(token); err != nil {
		a.fail(err)
	}
	// Fresh volume: a brand-new gateway reports lastSyncMs=0 until its first catalog
	// sync. Wait up to 45s for it; a still-zero sync means there is nothing to reconcile,
	// so exit 0 quietly without touching the DB, state.json, or latest.log.
	if a.apply && a.lastSyncMs == 0 {
		deadline := time.Now().Add(45 * time.Second)
		for time.Now().Before(deadline) && (a.lastSyncMs == 0 || a.lastError != "") {
			time.Sleep(2 * time.Second)
			if err := a.readPremium(token); err != nil {
				continue
			}
		}
		if a.lastSyncMs == 0 {
			return
		}
	}
	a.log = append(a.log, fmt.Sprintf("gateway uptime=%ds catalog version=%s tier=%s lastSyncMs=%d lastError=%s",
		a.uptimeS, a.appliedVer, a.appliedTier, a.lastSyncMs, a.lastError))

	// Stamp gate: an unchanged lastSyncMs has nothing new to reconcile — except due 24h
	// retry cooldowns, which must wake on the hourly scheduler without waiting for a new
	// catalog: run only readModels + reprobeOwned (feeds, the applied catalog, and the
	// rest of the reconciliation are skipped, leaving a.candidates nil, which
	// reprobeOwned copes with via row.SupportsTools), then fall through to the normal
	// end-of-main writeState/writeLog/notify block.
	retryWake := false
	if a.apply && !a.force && a.lastSyncMs == a.st.LastSyncMs {
		advanced := false
		if a.uptimeS < 60 {
			// The gateway restarted seconds ago; wait out the boot catalog sync. The stamp
			// to beat is the one read before the loop, not the one each poll just refreshed.
			deadline := time.Now().Add(45 * time.Second)
			prevSyncMs := a.lastSyncMs
			for time.Now().Before(deadline) {
				time.Sleep(2 * time.Second)
				if err := a.readPremium(token); err == nil && a.lastSyncMs != prevSyncMs && a.lastError == "" {
					advanced = true
					break
				}
			}
		}

		if !advanced {
			if !hasDueRetries(a.now, a.st) {
				return // quiet no-op; do NOT overwrite latest.log.
			}
			if err := a.readModels(token); err != nil {
				a.fail(err)
			}
			a.reprobeOwned(token)
			retryWake = true
		}
	}
	if !retryWake {
		// The candidate pool is filtered by the enabled keys, so the platform allowlist has
		// to be known before the feeds are turned into candidates.
		if err := a.readAllowedPlatforms(token); err != nil {
			a.fail(err)
		}
		if err := a.fetchFeeds(); err != nil {
			a.fail(err)
		}
		if err := a.readAppliedCatalog(); err != nil {
			a.fail(err)
		}
		if err := a.readModels(token); err != nil {
			a.fail(err)
		}

		a.cleanupHandover(token)
		a.patchCatalog(token)
		a.reprobeOwned(token)
		a.addMissing(token)
		a.borrowOwnedRanks(token)
		// Re-read rows so addMissing's new rows and borrowOwnedRanks' tiers are visible.
		if a.apply {
			if err := a.readModels(token); err != nil {
				a.fail(err)
			}
		}
		a.filterQuality(token)
	}

	if a.apply {
		if a.errs == 0 {
			a.st.LastSyncMs = a.lastSyncMs
		}
		if err := a.writeState(); err != nil {
			a.fail(err)
		}
		if a.changed || a.errs > 0 {
			if err := a.writeLog(); err != nil {
				fmt.Fprintln(os.Stderr, "models-sync:", err)
			}
			a.notify()
		}
		if a.errs > 0 {
			for _, l := range a.log {
				if strings.HasPrefix(l, "ERROR: ") {
					fmt.Fprintln(os.Stderr, l)
				}
			}
		}
	} else {
		if len(a.log) > 0 {
			fmt.Println(strings.Join(a.log, "\n"))
		}
		fmt.Println("dry run: no database or state changes")
	}
}
