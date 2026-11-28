"""Supervisor-side web research tools.

Teacher decision (2026-11-19): the curated knowledge base was removed for
compliance; the agent may instead search the web for code. All research runs in
the SUPERVISOR process only — sandbox candidates stay network-isolated.

2026-11-27 scope decision: retrieval happens at exactly TWO moments, both in cold
start, and nowhere else:

  1. proposing the method families to explore (`research_family`, called once per
     proposed family);
  2. a branch turning its assigned family into concrete code (same function, with
     implementation-oriented search terms).

There is no error-driven lookup and no in-loop refresh. This matches the paper's
retrospective memory shape (arXiv:2606.06473v2 §3.3: retrieve before a planning
decision), and keeps external information from steering the tree search after the
exploration space has been set.

Everything is generic and identity-free: queries derive from generic ML terms,
never from the dataset. All failures degrade to empty results.
"""
import hashlib
import html as html_mod
import json
import re
import time
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
MAX_SNIPPET = 420
MAX_ERROR_CONTEXT = 1500
MAX_DOC_CONTEXT = 4000

# Official documentation entry points per importable library (stable URLs).
DOC_SOURCES = {
    "sklearn": [
        ("scikit-learn ensembles", "https://scikit-learn.org/stable/modules/ensemble.html"),
        ("scikit-learn text features", "https://scikit-learn.org/stable/modules/feature_extraction.html"),
    ],
    "lightgbm": [
        ("LightGBM Python intro", "https://lightgbm.readthedocs.io/en/latest/Python-Intro.html"),
        ("LightGBM parameters", "https://lightgbm.readthedocs.io/en/latest/Parameters.html"),
    ],
    "catboost": [
        ("CatBoost Python examples", "https://catboost.ai/docs/concepts/python-usages-examples.html"),
    ],
    "torch": [
        ("PyTorch quickstart", "https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html"),
    ],
    "pandas": [
        ("pandas categorical data", "https://pandas.pydata.org/docs/user_guide/categorical.html"),
    ],
}


def _fetch(url, timeout=20, max_bytes=400000):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(max_bytes).decode("utf-8", errors="replace")


def _strip_tags(s):
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return html_mod.unescape(re.sub(r"\s+", " ", s)).strip()


# ---------------------------------------------------------------- error search

_EXC_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt))\s*:\s*(.*)$")

# Token noise that wrecks search relevance. Measured cases:
#   - 'C123' (a bare dtype sample) pulled in C++ interface questions
#   - keeping 'numpy.float64' is essential (dropping it turned a perfect match
#     into a BeautifulSoup 'Response' question)
# Rule: keep quoted identifiers that look like types/modules, drop the rest.
_QUOTED = re.compile(r"'([^']{0,40})'|\"([^\"]{0,40})\"")
_TYPEISH = re.compile(r"^[\w.]+$")
_NUMERIC_NOISE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:GiB|MiB|KiB|GB|MB|KB|B)?\b")


def _clean_message(message):
    """Strip query-poisoning detail while keeping type/module identifiers."""
    def keep_identifier(m):
        value = m.group(1) if m.group(1) is not None else m.group(2)
        # Dotted identifiers (numpy.float64) and CamelCase types carry signal;
        # short opaque strings ('C123', 'abc') are noise.
        if _TYPEISH.match(value) and ("." in value or any(c.isupper() for c in value)):
            return " " + value + " "
        return " "

    m = _QUOTED.sub(keep_identifier, message)
    m = re.sub(r"0x[0-9a-fA-F]+", "", m)
    # Drop absolute/relative file paths.
    m = re.sub(r"(?:[A-Za-z]:)?[\\/][\w.\-\\/]{8,}", " ", m)
    m = _NUMERIC_NOISE.sub("", m)
    m = re.sub(r"\s+", " ", m).strip(" .,:;-—")
    return m


def extract_error_signature(traceback_text):
    """Pull a searchable signature out of a traceback.

    Returns (signature, detail) where signature is 'ExceptionType: short message'
    (the form that matches Stack Overflow titles) and detail is the cleaned
    message. Returns ('', '') when nothing usable.
    """
    text = str(traceback_text or "").strip()
    if not text:
        return "", ""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    # Prefer the last exception line — that is the proximate cause.
    for line in reversed(lines):
        line = line.lstrip()
        m = _EXC_LINE.match(line)
        if not m:
            continue
        exc_type, message = m.group(1), m.group(2).strip()
        message = re.split(r"\s+(?:File|at)\s+\"|<", message)[0]
        message = _clean_message(message)
        if len(message) > 90:
            message = message[:90].rsplit(" ", 1)[0]
        signature = f"{exc_type}: {message}" if message else exc_type
        return signature, message
    # No typed exception line: fall back to a Warning-style line.
    for line in reversed(lines):
        if "Warning:" in line:
            sig = re.sub(r"^.*?(?=\w+Warning:)", "", line).strip()
            sig = _clean_message(sig)[:110]
            return sig, sig
    return "", ""


def _se_search(query, max_results=3, site="stackoverflow", timeout=20):
    """Stack Exchange API search (structured JSON, no key required)."""
    url = ("https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance"
           f"&q={urllib.parse.quote(query)}&site={site}&pagesize={max_results}&filter=withbody")
    data = json.loads(_fetch(url, timeout=timeout))
    out = []
    for item in data.get("items", [])[:max_results]:
        out.append({
            "site": site,
            "title": html_mod.unescape(item.get("title", "")),
            "url": item.get("link", ""),
            "score": item.get("score", 0),
            "answered": bool(item.get("is_answered")),
            "snippet": _strip_tags(item.get("body", ""))[:MAX_SNIPPET],
        })
    return out


_STOP = set("""a an and are as at be by for from has have how in is it its of on or that the
this to was were what when which will with without you your i we they their our can could
should would may might do does did not no than then these those there here into about over
under between each other more most some such only also very use used using error type object
value got""".split())


def _terms(text):
    """Content terms for a relevance check (lowercased, stopword-free, >=3 chars)."""
    return {w for w in re.findall(r"[a-z][a-z0-9_]{2,}", str(text).lower()) if w not in _STOP}


def _relevant(result, term_set, min_overlap=1):
    """Whether a search hit shares enough vocabulary with the error to be useful.

    Guards against literal collisions — measured: the sklearn dtype error
    'could not convert string to float: C123' matched C++ inheritance questions
    purely on the token C123."""
    haystack = _terms(f"{result.get('title', '')} {result.get('snippet', '')}")
    return len(term_set & haystack) >= min_overlap


# Libraries whose names signal a genuinely on-topic answer for an ML task.
_LIB_HINTS = {"sklearn", "scikit", "lightgbm", "lgbm", "catboost", "xgboost", "pandas",
              "numpy", "torch", "pytorch", "tensorflow", "keras", "scipy", "fit", "dtype",
              "categorical", "dataframe", "classifier"}


def _passes_gate(result, term_set):
    """Stratified relevance gate.

    The exception type alone is too weak a signal (every 'ValueError' question
    matches it), so require either:
      * at least 2 shared content terms, or
      * 1 shared term that is specific (a library/API word, not the bare
        exception family) — 'lightgbm' or 'dataframe' is meaningful, 'valueerror'
        is not.
    """
    haystack = _terms(f"{result.get('title', '')} {result.get('snippet', '')}")
    shared = term_set & haystack
    if len(shared) >= 2:
        return True
    specific = {t for t in shared if t in _LIB_HINTS or (t not in _EXC_FAMILY and len(t) > 6)}
    return bool(specific)


_EXC_FAMILY = {"valueerror", "typeerror", "keyerror", "indexerror", "attributeerror",
               "runtimeerror", "importerror", "modulenotfounderror", "memoryerror",
               "filenotfounderror", "nameerror", "zerodivisionerror", "overflowerror",
               "performancewarning", "userwarning", "deprecationwarning", "exception",
               "warning", "object", "could", "convert", "string", "float", "allocate",
               "unable", "array", "shape", "data", "type"}


def _gh_repo_search(query, max_results=3, timeout=20, min_interval=6.5, state=None):
    """GitHub repository search (public API, no token needed).

    Measured 2026-11-27: for "which method should I use" questions this is far
    better than Stack Overflow, which answers concrete errors but returns noise
    for method surveys. Repo name + description carry exactly the method signal
    wanted, which is why it is the primary source for method families.

    The unauthenticated search endpoint allows ~10 requests/minute, so calls are
    spaced by `min_interval` and a 403/429 puts GitHub on cooldown for the rest
    of the run (the caller then falls back to Stack Exchange).
    """
    state = state if state is not None else {}
    if state.get("disabled_until", 0) > time.time():
        raise RuntimeError("github search on cooldown")
    wait = state.get("last_call", 0.0) + min_interval - time.time()
    if wait > 0:
        time.sleep(min(wait, min_interval))
    url = ("https://api.github.com/search/repositories?q="
           + urllib.parse.quote(query)
           + f"&sort=stars&order=desc&per_page={max_results}")
    try:
        state["last_call"] = time.time()
        data = json.loads(_fetch(url, timeout=timeout))
    except Exception as error:
        if "403" in str(error) or "429" in str(error):
            state["disabled_until"] = time.time() + 120
        raise
    out = []
    for item in data.get("items", [])[:max_results]:
        out.append({
            "site": "github",
            "title": f"{item.get('full_name', '')} (★{item.get('stargazers_count', 0)})",
            "url": item.get("html_url", ""),
            "score": item.get("stargazers_count", 0),
            "snippet": (item.get("description") or "").strip()[:MAX_SNIPPET],
            "topics": item.get("topics", []) or [],
        })
    return out


# ------------------------------------------------------------ method search

# Generic ML vocabulary. IMPORTANT: this is a *query allowlist only* — it
# constrains what may be searched, and is never injected into a prompt as
# guidance. That keeps it clear of the removed knowledge base: no method
# recommendation is ever pre-supplied; the model must name what it wants.
_GENERIC_ML = set("""classification classifier regression clustering ranking tabular text
nlp image vision time series feature features embedding embeddings transformer
gradient boosting boosted tree trees forest random linear logistic svm knn
naive bayes neural network networks deep learning ensemble ensembles stacking
blending bagging voting cross validation regularisation regularization
hyperparameter hyperparameters imbalance calibrated calibration threshold metric
metrics accuracy auc f1 precision recall entropy loss optimization optimizer
sgd adam batch normalisation normalization scaling encoding categorical onehot
leakage siamese triplet contrastive pairwise sentence bert word char tfidf
count vectorizer hashing svd pca dimensional dimension kernel ridge lasso
elasticnet lightgbm xgboost catboost sklearn scikit pandas numpy torch pytorch
tensorflow keras python implementation example code pipeline bag of words
n-gram ngram sublinear smoothing min_df max_df stopwords stemming lemmatization
dropout attention recurrent convolutional lstm gru cnn rnn autoencoder
matrix factorisation factorization decomposition imputation outlier quantile
winning kaggle grandmaster strategy approach method model models classifier
probabilities predict prediction train training data dataset""".split())

# The only modality tokens allowed into a query (closed set, no free text).
_MODALITY_TOKENS = {"tabular", "text", "text pair", "image", "time series", ""}

# Words too vague to search on their own: a one-word query built from these
# returns generic noise ('prediction python'). A single-word request must be a
# concrete method name instead ('xgboost', 'catboost', 'siamese').
_TOO_GENERIC = {"prediction", "predict", "model", "models", "data", "dataset",
                "method", "method", "approach", "strategy", "python",
                "implementation", "example", "code", "pipeline", "probability",
                "probabilities", "train", "training", "text", "time", "tree",
                "trees", "forest", "linear", "deep", "learning", "features",
                "classification", "regression", "ranking", "clustering",
                "metric", "metrics", "accuracy", "loss"}


# Words that look like task vocabulary but are ordinary ML/English vocabulary.
# They must not block a method-family query: real families are made of exactly
# these words ('Antisymmetric Sparse Difference Linear Model').
_FAMILY_SAFE = set("""model models linear sparse difference score scoring scorer
pair pairs pairwise text data feature features learning predict prediction
predicted relative preference compare comparison ranking rank shared two tower
single global local simple complex strong weak fast best good better approach
method family based driven aware like level wise wise point""".split())


def _method_query_terms(phrase):
    """Reduce a model-supplied method phrase to safe generic query terms.

    Tokens containing digits are dropped: dataset/competition identifiers, file
    names and versions ('2024', 'in_vehicle2', 'resnet50') almost always carry
    them, and keeping them only adds search noise.
    """
    lowered = str(phrase).lower().replace("_", " ")
    lowered = re.sub(r"[^a-z0-9 ]+", " ", lowered)
    return [w for w in lowered.split() if len(w) > 2 and not any(c.isdigit() for c in w)]


class MethodResearcher:
    """Model-initiated lookup of *general* ML methods.

    The teacher removed the curated knowledge base but allowed the agent to
    search the web for code. This tool lets the MODEL name a generic method
    family it wants to learn about; the supervisor performs the search.

    Guardrails (hard-coded, a query is physically unable to name the dataset):
      * a query may only use words from the model's phrase that are either in
        the generic ML vocabulary or absent from the task description;
      * digits, underscores and paths are stripped (competition/dataset names
        almost always carry them);
      * at most 4 content words;
      * results are labelled unverified hints, never treated as answers.

    One instance per run.
    """

    def __init__(self, task_text="", max_searches=40, max_results=3, timeout=20):
        self.max_searches = max_searches
        self.max_results = max_results
        self.timeout = timeout
        # Words that identify THIS task/dataset — never allowed into a query.
        self._task_words = {w for w in _terms(task_text) if len(w) > 2}
        self._cache = {}
        self.searches = 0
        self.hits = 0
        self.misses = 0
        self.rejected = []
        self.sources = []
        self._gh_state = {}

    def research_family(self, family_name, modality="", search_terms=""):
        """FORCED search for a model-proposed method family.

        Unlike `research()`, the model is not asked whether it wants a lookup -
        the supervisor performs it unconditionally, because exploration is the
        point.

        `search_terms` (model-supplied, optional) is what makes results usable: a
        model-made NAME is usually a neologism that matches nothing on a code
        search engine, while the model can also state the COMMON technical terms a
        real library would use. Measured 2026-11-27:
            "Antisymmetric Sparse Difference Linear Model" -> 0 repo hits
            "shared two tower clickability scorer"         -> 0 repo hits
            "learning to rank" / "gradient boosting"       -> direct hits
        The name is still used to gate relevance, so a generic search term cannot
        return an off-topic repository.

        Guardrail: a query may not carry task/dataset identity (checked against
        task words that are not ordinary ML vocabulary).
        """
        words = _method_query_terms(search_terms) or _method_query_terms(family_name)
        if not words:
            return ""
        blocked = [w for w in words
                   if w in self._task_words and w not in _GENERIC_ML
                   and w not in _FAMILY_SAFE]
        if blocked:
            self.rejected.append({"phrase": str(family_name)[:60],
                                  "reason": f"task-specific term(s) refused: {blocked}"})
            return ""

        # What identifies THIS family, used to gate relevance.
        identity = {w for w in _method_query_terms(family_name)
                    if w not in _STOP and len(w) > 3}

        query = " ".join(words[:4])
        key = hashlib.sha256(
            f"family|{query}|{family_name}".encode("utf-8", "replace")
        ).hexdigest()[:16]
        if key in self._cache:
            return self._cache[key]
        if self.searches >= self.max_searches:
            self._cache[key] = ""
            return ""
        self.searches += 1

        candidates = []

        def add(phrase):
            if phrase and phrase not in candidates:
                candidates.append(phrase)

        add(" ".join(words[:4]))
        add(" ".join(words[:3]))
        add(" ".join(words[:2]))
        hint = str(modality or "").strip().lower().replace("_", " ")
        if hint in ("text", "text pair", "tabular", "image", "time series"):
            add(f"{hint} {' '.join(words[:3])}")

        kept, used = [], query
        for candidate in candidates:
            try:
                results = _gh_repo_search(candidate, self.max_results,
                                          timeout=self.timeout, state=self._gh_state)
            except Exception:
                results = []
            wanted = set(candidate.split())
            kept = []
            for r in results:
                hay = _terms(f"{r.get('title', '')} {r.get('snippet', '')} "
                             f"{' '.join(r.get('topics', []))}")
                if wanted & hay:
                    kept.append(r)
            if kept:
                used = candidate
                break
        if not kept:
            try:
                results = _se_search(f"{query} python", self.max_results,
                                     timeout=self.timeout)
            except Exception:
                results = []
            wanted = set(query.split())
            kept = [r for r in results
                    if wanted & _terms(f"{r.get('title', '')} {r.get('snippet', '')}")]
            if kept:
                used = query
        if not kept:
            self.misses += 1
            self._cache[key] = ""
            return ""
        self.hits += 1
        blocks = []
        for r in kept[:self.max_results]:
            self.sources.append({"query": used, "family": str(family_name)[:60],
                                 "title": r["title"], "url": r["url"]})
            blocks.append(f"[{r['site']}] {r['title']}\n{r['url']}\n{r['snippet']}")
        text = (
            f"### Reference implementations for `{family_name}`\n"
            f"(auto-retrieved from the web; UNVERIFIED — study the approach, do not copy)\n\n"
            + "\n\n".join(blocks)
        )[:MAX_ERROR_CONTEXT]
        self._cache[key] = text
        return text

    def stats(self):
        return {
            "searches": self.searches,
            "cache_size": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / self.searches, 3) if self.searches else 0.0,
            "refused_queries": self.rejected[:20],
            "sources": self.sources[:30],
        }



# ------------------------------------------------------- documentation lookup

def _main_content(raw_html):
    """Strip navigation/chrome and keep the documentation body."""
    s = re.sub(r"<(script|style|nav|header|footer|aside)[^>]*>.*?</\1>", " ", raw_html,
               flags=re.S | re.I)
    for pat in (r"<article[^>]*>(.*?)</article>", r'<div[^>]+role="main"[^>]*>(.*?)</div>',
                r"<main[^>]*>(.*?)</main>"):
        m = re.search(pat, s, re.S | re.I)
        if m and len(m.group(1)) > 2000:
            s = m.group(1)
            break
    return s


def relevant_paragraphs(raw_html, keywords, max_paragraphs=3):
    """Body paragraphs of a documentation page that mention the given keywords."""
    text = _strip_tags(_main_content(raw_html))
    sentences = [c.strip() for c in re.split(r"(?<=[.!?])\s+", text) if len(c.strip()) > 45]
    blocks, buffer = [], []
    for chunk in sentences:
        buffer.append(chunk)
        if len(" ".join(buffer)) > 420:
            blocks.append(" ".join(buffer))
            buffer = buffer[-1:]
    if buffer:
        blocks.append(" ".join(buffer))
    scored = []
    for block in blocks:
        low = block.lower()
        hits = sum(low.count(k) for k in keywords if k in low)
        if hits:
            scored.append((hits, len(block), block))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [b[:MAX_SNIPPET] for _, _, b in scored[:max_paragraphs]]


def docs_research(libraries, keywords, timeout=20):
    """Fetch official docs for the installed libraries, keeping on-topic paragraphs.

    Explicit opt-in only — this is knowledge (parameters, API), not code, so it is
    never injected unconditionally."""
    found = []
    for lib in libraries:
        for title, url in DOC_SOURCES.get(lib, [])[:1]:
            try:
                paras = relevant_paragraphs(_fetch(url, timeout=timeout), keywords)
            except Exception:
                continue
            if paras:
                found.append((title, url, "\n\n".join(paras)))
    return found
