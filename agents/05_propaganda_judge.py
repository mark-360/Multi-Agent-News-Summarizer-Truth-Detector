"""Propaganda & Logical Fallacies Detector (LoRA ON) + Validation Judge (LoRA OFF)."""

from agents.gemma_client import GemmaClient

PROPAGANDA_LABELS = [
    "Appeal_to_Authority",
    "Appeal_to_Fear-Prejudice",
    "Appeal_to_Hypocrisy",
    "Appeal_to_Popularity",
    "Appeal_to_Values",
    "Causal_Oversimplification",
    "Conversation_Killer",
    "Doubt",
    "Exaggeration-Minimisation",
    "False_Dilemma-No_Choice",
    "Flag_Waving",
    "Guilt_by_Association",
    "Loaded_Language",
    "Name_Calling-Labeling",
    "Questioning_the_Reputation",
    "Red_Herring",
    "Repetition",
    "Slogans",
    "Straw_Man",
]

DETECTOR_PROMPT = """You are a propaganda detection model.

Identify all propaganda techniques in the given text.

Available techniques:
{labels}

Instructions:
1. Require manipulative intent: Neutral reporting, ordinary opinions, criticism, colloquialisms, and figurative metaphors are not propaganda—return empty lists if no technique is clearly used.
2. Prioritize specificity: Prefer the most specific applicable technique over broad catch-all labels like Loaded_Language or Name_Calling-Labeling.
3. Ground every label in the text: Only include a technique if you can isolate the exact span enacting it, and use multiple labels only when each is independently supported.

Return ONLY valid JSON with this structure:
{{"techniques": [], "spans": [{{"technique": "", "text": "", "start": 0, "end": 0}}], "explanation": ""}}

If there is no propaganda, return empty techniques and spans.

BERT sentence-level signals (supporting context):
{bert_hint}

Text:
{text}"""

JUDGE_PROMPT = """You are a careful, independent propaganda judge auditing another model's output for a news reader.

Rules:
1. First judge the news text independently. Require manipulative intent: neutral reporting, factual quotes, and ordinary criticism are NOT propaganda.
2. Then check whether the detector's verdict, techniques, and explanation are genuinely supported by the text. Remember that the detector can over-flag neutral news or miss propaganda.

Rubric for detector_quality_score (1 to 5):
5: Correct verdict, grounded techniques/spans, and accurate explanation.
4: Correct verdict with minor issues in technique choice or explanation.
3: Borderline case or right verdict with weak or partially ungrounded reasoning.
2: Wrong verdict or clearly misleading explanation on an ambiguous passage.
1: Clearly wrong verdict or hallucinated propaganda/techniques.

Return ONLY valid JSON with this exact format:
{{"verdict": "propaganda or not_propaganda", "agrees_with_detector": true, "detector_quality_score": 1, "self_confidence": 0.0, "explanation": "One to two clear sentences explaining why the news is or is not propaganda."}}

News text:
{text}

BERT propaganda ratio: {bert_ratio}
Detector verdict: {detector_verdict}
Detector techniques: {detector_techniques}
Detector explanation: {detector_explanation}"""


class PropagandaDetectorAndJudge:
    def __init__(self, gemma_client=None):
        self.gemma = gemma_client

    def _client(self):
        return self.gemma or GemmaClient.get_shared()

    def detect(self, text, bert_result=None):
        bert_result = bert_result or {}
        top_sents = bert_result.get("top_flagged_sentences", [])
        if top_sents:
            bert_hint = "\n".join(f"- (score={s['score']:.2f}) {s['text']}" for s in top_sents[:5])
        else:
            bert_hint = "No high-scoring sentences flagged by BERT."

        prompt = DETECTOR_PROMPT.format(
            labels=", ".join(PROPAGANDA_LABELS),
            bert_hint=bert_hint,
            text=text.strip(),
        )
        parsed, _ = self._client().generate_json(prompt=prompt, use_lora=True, max_new_tokens=512)
        parsed = parsed or {}
        techniques = parsed.get("techniques") or []
        spans = parsed.get("spans") or []
        explanation = str(parsed.get("explanation") or "").strip()
        return {
            "techniques": [str(t) for t in techniques],
            "spans": spans if isinstance(spans, list) else [],
            "explanation": explanation,
            "verdict": "propaganda" if techniques else "not_propaganda",
        }

    def judge(self, text, detector_out, bert_result=None):
        bert_ratio = round(float((bert_result or {}).get("article_propaganda_ratio", 0.0)), 3)
        prompt = JUDGE_PROMPT.format(
            text=text.strip(),
            bert_ratio=bert_ratio,
            detector_verdict=detector_out.get("verdict", "not_propaganda"),
            detector_techniques=", ".join(detector_out.get("techniques", [])) or "None",
            detector_explanation=detector_out.get("explanation", ""),
        )
        parsed, _ = self._client().generate_json(prompt=prompt, use_lora=False, max_new_tokens=384)
        parsed = parsed or {}
        verdict = str(parsed.get("verdict", detector_out.get("verdict", "not_propaganda"))).strip().lower()
        verdict = "propaganda" if verdict == "propaganda" else "not_propaganda"
        conf = parsed.get("self_confidence", 0.7)
        try:
            conf = max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            conf = 0.7
        return {
            "verdict": verdict,
            "agrees_with_detector": verdict == detector_out.get("verdict"),
            "detector_quality_score": parsed.get("detector_quality_score", 3),
            "confidence": round(conf, 4),
            "explanation": str(parsed.get("explanation") or "").strip(),
        }
