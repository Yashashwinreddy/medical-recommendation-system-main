from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from fuzzywuzzy import process  # type: ignore
except Exception:
    from difflib import SequenceMatcher

    def _ratio(a: str, b: str) -> int:
        return int(SequenceMatcher(None, a, b).ratio() * 100)

    class _ProcessFallback:
        @staticmethod
        def extractOne(q: str, choices):
            best = None
            best_score = -1
            for c in choices:
                sc = _ratio(q, c)
                if sc > best_score:
                    best_score = sc
                    best = c
            if best is None:
                return None
            return (best, best_score)

    process = _ProcessFallback()


def _norm_token(x: Any) -> str:
    return str(x).strip().lower().replace(" ", "_")


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


@dataclass(frozen=True)
class SymptomMatch:
    query: str
    matched: str
    score: int


def discover_symcat_pkls(base_dir: str, max_files: int = 50) -> List[str]:
    """
    Recursively discover .pkl files under base_dir.
    max_files is a safety cap to avoid pathological repos.
    """
    out: List[str] = []
    if not base_dir or not os.path.isdir(base_dir):
        return out
    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith(".pkl"):
                out.append(os.path.join(root, f))
                if len(out) >= max_files:
                    return sorted(out)
    return sorted(out)


def _iter_edges_from_obj(obj: Any) -> Iterable[Tuple[str, str, float]]:
    """
    Best-effort SymCat pickle parsing.

    Supports common shapes:
    - dict[disease] -> dict[symptom] = prob
    - dict[disease] -> list[symptom] (implied prob=1.0)
    - dict[disease] -> list[(symptom, prob)]
    - list[(disease, symptom, prob)]
    - pandas.DataFrame with columns resembling: disease, symptom, prob
    """
    # pandas.DataFrame
    if hasattr(obj, "columns") and hasattr(obj, "iterrows"):
        cols = {str(c).strip().lower(): c for c in list(getattr(obj, "columns", []))}
        d_col = cols.get("disease") or cols.get("dx") or cols.get("condition")
        s_col = cols.get("symptom") or cols.get("finding")
        p_col = cols.get("prob") or cols.get("probability") or cols.get("p") or cols.get("weight")
        # Some SymCat exports use numeric tags and explicit/implicit symptom index arrays
        # Example columns: disease_tag, explicit_symptoms, implicit_symptoms
        if not d_col and "disease_tag" in cols:
            d_col = cols.get("disease_tag")
        if not s_col and ("explicit_symptoms" in cols or "implicit_symptoms" in cols):
            # We'll handle below by extracting indices from these dict/array fields
            for _, row in obj.iterrows():  # type: ignore[attr-defined]
                disease = row.get(cols.get("disease_tag")) if cols.get("disease_tag") else None
                # gather symptom indices from explicit/implicit fields
                symptom_indices = []
                for key in ("explicit_symptoms", "implicit_symptoms"):
                    if key in cols:
                        entry = row[cols[key]]
                        # entry often a dict like {True: array([...]), False: []}
                        if isinstance(entry, dict):
                            for v in entry.values():
                                try:
                                    # numpy arrays or lists
                                    for idx in list(v):
                                        symptom_indices.append(idx)
                                except Exception:
                                    continue
                        else:
                            try:
                                for idx in list(entry):
                                    symptom_indices.append(idx)
                            except Exception:
                                continue
                for idx in symptom_indices:
                    if idx is None:
                        continue
                    yield (str(disease), str(idx), 1.0)
            return
        if d_col and s_col:
            for _, row in obj.iterrows():  # type: ignore[attr-defined]
                disease = row[d_col]
                symptom = row[s_col]
                prob = row[p_col] if p_col else 1.0
                yield (str(disease), str(symptom), float(prob))
            return

    # list/tuple of edges
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                d, s, p = item
                yield (str(d), str(s), float(p))
            elif isinstance(item, dict):
                # sometimes serialized as {"disease":..., "symptom":..., "prob":...}
                d = item.get("disease") or item.get("dx") or item.get("condition")
                s = item.get("symptom") or item.get("finding")
                p = item.get("prob") or item.get("probability") or item.get("p") or item.get("weight") or 1.0
                if d is not None and s is not None:
                    yield (str(d), str(s), float(p))
        return

    # dict forms
    if isinstance(obj, dict):
        for disease, v in obj.items():
            if v is None:
                continue
            # disease -> symptom -> prob
            if isinstance(v, dict):
                for symptom, prob in v.items():
                    if symptom is None:
                        continue
                    yield (str(disease), str(symptom), float(prob) if prob is not None else 1.0)
                continue
            # disease -> list[(sym, prob)] or list[sym]
            if isinstance(v, (list, tuple)):
                for item in v:
                    if item is None:
                        continue
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        symptom, prob = item
                        yield (str(disease), str(symptom), float(prob))
                    else:
                        yield (str(disease), str(item), 1.0)
                continue
    return


class SymCatKnowledgeBase:
    """
    In-memory weighted Disease --(probability)--> Symptom knowledge base built from SymCat pickles.
    """

    def __init__(self, disease_to_symptom_prob: Dict[str, Dict[str, float]]):
        self.disease_to_symptom_prob: Dict[str, Dict[str, float]] = disease_to_symptom_prob

        # Reverse index for fast candidate generation
        symptom_to_disease_prob: Dict[str, Dict[str, float]] = {}
        for d, sym_map in self.disease_to_symptom_prob.items():
            for s, p in sym_map.items():
                symptom_to_disease_prob.setdefault(s, {})[d] = p
        self.symptom_to_disease_prob = symptom_to_disease_prob

        # Fuzzy matching index
        self._symptom_norm_to_canonical: Dict[str, str] = {_norm_token(s): s for s in symptom_to_disease_prob.keys()}
        self._symptom_norm_keys: List[str] = list(self._symptom_norm_to_canonical.keys())

    @classmethod
    def from_pickles(cls, pkl_paths: Sequence[str]) -> "SymCatKnowledgeBase":
        disease_to_symptom_prob: Dict[str, Dict[str, float]] = {}

        for pkl_path in pkl_paths:
            obj = None
            # First try a raw pickle.load (fast), but many SymCat exports are pandas pickles
            # that can fail with incompatible pandas/numpy versions. Fall back to
            # pandas.read_pickle for better compatibility.
            try:
                with open(pkl_path, "rb") as f:
                    obj = pickle.load(f)
            except Exception as e_pickle:
                try:
                    import pandas as _pd

                    obj = _pd.read_pickle(pkl_path)
                    print(f"INFO: Loaded pickle via pandas.read_pickle: {pkl_path}")
                except Exception as e_pd:
                    print(f"WARN: Could not load pickle {pkl_path}: {e_pickle}")
                    print("WARN: pandas.read_pickle also failed:", e_pd)
                    continue

            for disease, symptom, prob in _iter_edges_from_obj(obj):
                d = str(disease).strip()
                s = str(symptom).strip()
                if not d or not s:
                    continue

                # SymCat weights should be probabilities; clamp defensively
                p = _clamp01(float(prob))

                disease_to_symptom_prob.setdefault(d, {})
                # Keep max probability if duplicates appear across files
                prev = disease_to_symptom_prob[d].get(s)
                disease_to_symptom_prob[d][s] = p if prev is None else max(prev, p)

        return cls(disease_to_symptom_prob)

    @property
    def diseases(self) -> List[str]:
        return sorted(self.disease_to_symptom_prob.keys())

    @property
    def symptoms(self) -> List[str]:
        return sorted(self.symptom_to_disease_prob.keys())

    def match_symptom(self, symptom_query: str, min_score: int = 80) -> Optional[SymptomMatch]:
        q = _norm_token(symptom_query)
        if not q or not self._symptom_norm_keys:
            return None

        if q in self._symptom_norm_to_canonical:
            return SymptomMatch(query=symptom_query, matched=self._symptom_norm_to_canonical[q], score=100)

        best = process.extractOne(q, self._symptom_norm_keys)
        if not best:
            return None
        key, score = best
        if score < min_score:
            return None
        return SymptomMatch(query=symptom_query, matched=self._symptom_norm_to_canonical[key], score=int(score))

    def rank_diseases(
        self,
        symptoms: Sequence[str],
        top_k: int = 5,
        min_match_score: int = 80,
    ) -> Tuple[List[Tuple[str, float]], List[SymptomMatch]]:
        """
        Returns (ranked_diseases, symptom_matches)
        ranked_diseases: list of (disease, score) where score in [0..1]

        Scoring uses a noisy-OR aggregation across matched symptoms:
          score(d) = 1 - Π_s (1 - P(symptom_s | d))
        """
        matches: List[SymptomMatch] = []
        for s in symptoms:
            m = self.match_symptom(s, min_score=min_match_score)
            if m:
                matches.append(m)

        if not matches:
            return ([], [])

        # Candidate set: union of diseases that connect to any matched symptom
        prod_not: Dict[str, float] = {}  # Π (1 - p)
        for m in matches:
            for d, p in self.symptom_to_disease_prob.get(m.matched, {}).items():
                prod_not[d] = prod_not.get(d, 1.0) * (1.0 - _clamp01(float(p)))

        ranked = [(d, _clamp01(1.0 - prod)) for d, prod in prod_not.items()]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return (ranked[: max(1, int(top_k))], matches)

    def to_json(self) -> str:
        return json.dumps(self.disease_to_symptom_prob, indent=2, ensure_ascii=False)

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

