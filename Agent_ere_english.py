import json
import os
from typing import Dict

from tqdm import tqdm

from openai import OpenAI
from typing_extensions import List
from string import Template

# OpenAI-compatible client pointing to the inference endpoint
client = OpenAI(
    api_key="YOUR_API_KEY_HERE",   # replace with your key; do not commit secrets
)

# --- Entity and relation taxonomy (Classical Chinese geographic domain) ---

ENTITY_CATEGORIES: List[Dict[str, str]] = [
    {"label": "官署",      "description": "Ancient government office buildings."},
    {"label": "行政区划",  "description": "Administrative regions established by the state for local governance."},
    {"label": "寺院",      "description": "Buddhist religious sites for monastic practice and worship."},
    {"label": "祭祀场所",  "description": "Ritual sites for sacrifices to deities or ancestors, both state and folk."},
    {"label": "交通设施",  "description": "Infrastructure providing transportation and postal relay services."},
    {"label": "学校",      "description": "Educational and examination institutions and their buildings."},
    {"label": "宫殿",      "description": "Imperial residences and administrative palaces."},
    {"label": "园林",      "description": "Scenic garden areas and architectural complexes for leisure."},
    {"label": "道观",      "description": "Taoist religious sites for deity worship and ritual."},
    {"label": "经济活动设施", "description": "Sites for economic activity, storage, and trade."},
    {"label": "府邸宅邸",  "description": "Private residences of officials or wealthy households."},
    {"label": "山脉",      "description": "Mountains and related landform units in natural geography."},
    {"label": "城市内部区划", "description": "Administrative or functional subdivisions within a city."},
    {"label": "桥梁",      "description": "Structures spanning waterways or obstacles connecting transportation routes."},
    {"label": "水系",      "description": "Natural or artificial bodies of water."},
    {"label": "军事设施",  "description": "Military facilities and organization-related entities."},
    {"label": "古迹",      "description": "Historically significant buildings or ruins."},
    {"label": "民居",      "description": "Dwellings of ordinary civilians."},
    {"label": "街道",      "description": "Urban road networks and street names forming the city skeleton."},
    {"label": "乡镇",      "description": "Grassroots administrative units or settlements."},
    {"label": "暂殡处所",  "description": "Temporary burial sites for royalty and nobility, often in temples."},
    {"label": "水利设施",  "description": "Water resource management and utilization works for irrigation and flood control."},
    {"label": "市民生活",  "description": "Commercial and entertainment venues for everyday civic life."},
    {"label": "社会福利设施", "description": "Sites providing social relief and welfare for vulnerable groups."},
]

RELATION_CATEGORIES: List[Dict[str, str]] = [
    {"label": "位于",           "description": "Entity1 is geographically located at Entity2."},
    {"label": "旧址位于",       "description": "The former site of Entity1 is at Entity2."},
    {"label": "改建",           "description": "Entity1 was rebuilt into Entity2."},
    {"label": "包含",           "description": "Entity1 contains Entity2 (larger contains smaller)."},
    {"label": "隶属",           "description": "Entity1 is subordinate to Entity2 (smaller subordinate to larger)."},
    {"label": "别名",           "description": "Entity2 is an alias of Entity1."},
    {"label": "旧名",           "description": "Entity2 is the former name of Entity1."},
    {"label": "更名",           "description": "Entity1 was renamed to Entity2."},
    {"label": "距离",           "description": "There is an explicitly described distance between Entity1 and Entity2."},
    {"label": "迁移",           "description": "Entity1 was relocated to Entity2."},
    {"label": "相邻",           "description": "Entity1 and Entity2 are adjacent."},
    {"label": "交界",           "description": "The boundaries of Entity1 and Entity2 intersect."},
    {"label": "起点",           "description": "Entity2 is the starting point of Entity1."},
    {"label": "终点",           "description": "Entity2 is the ending point of Entity1."},
    {"label": "交汇",           "description": "Entity1 and Entity2 converge."},
    {"label": "通往",           "description": "Entity1 leads to Entity2."},
    {"label": "方位关系（东）", "description": "Entity1 is to the east of Entity2."},
    {"label": "方位关系（南）", "description": "Entity1 is to the south of Entity2."},
    {"label": "方位关系（西）", "description": "Entity1 is to the west of Entity2."},
    {"label": "方位关系（北）", "description": "Entity1 is to the north of Entity2."},
    {"label": "方位关系（内）", "description": "Entity1 is inside Entity2."},
    {"label": "方位关系（外）", "description": "Entity1 is outside Entity2."},
    {"label": "方位关系（左）", "description": "Entity1 is to the left of Entity2."},
    {"label": "方位关系（右）", "description": "Entity1 is to the right of Entity2."},
    {"label": "方位关系（上）", "description": "Entity1 is above Entity2."},
    {"label": "方位关系（下）", "description": "Entity1 is below Entity2."},
    {"label": "方位关系（前）", "description": "Entity1 is in front of Entity2."},
    {"label": "方位关系（后）", "description": "Entity1 is behind Entity2."},
    {"label": "方位关系（侧）", "description": "Entity1 is to the side of Entity2."},
    {"label": "方位关系（东北）", "description": "Entity1 is to the northeast of Entity2."},
    {"label": "方位关系（东南）", "description": "Entity1 is to the southeast of Entity2."},
    {"label": "方位关系（西南）", "description": "Entity1 is to the southwest of Entity2."},
    {"label": "方位关系（西北）", "description": "Entity1 is to the northwest of Entity2."},
    {"label": "方位关系（相对）", "description": "Entity1 and Entity2 face each other (explicitly stated in text)."},
]

ENTITY_LABELS = [c["label"] for c in ENTITY_CATEGORIES]
RELATION_LABELS = [c["label"] for c in RELATION_CATEGORIES]


def entity_categories_block() -> str:
    return "\n".join([f"【{c['label']}】{c['description']}" for c in ENTITY_CATEGORIES])


def relation_categories_block() -> str:
    return "\n".join([f"【{c['label']}】{c['description']}" for c in RELATION_CATEGORIES])


# Few-shot system prompt template
SYSTEM_PROMPT_TMPL = Template("""
You are a geographic and institutional information extraction engine for Classical Chinese historical texts.
Your task is to perform named entity recognition (NER) and relation extraction (RE) on the given Classical Chinese sentence.

[Valid entity types and definitions]
$ENTITY_CATEGORIES_BLOCK

[Valid relation types and definitions]
$RELATION_CATEGORIES_BLOCK

[CRITICAL formatting rules — follow exactly]:
1) The input is a single sentence or short passage from a Classical Chinese historical text; this is the raw text you must process.
2) Entity types must be drawn exclusively from the following enumeration (generate no others): $ENTITY_LABELS
3) Relation types must be drawn exclusively from the following enumeration (generate no others): $RELATION_LABELS
4) Return a single JSON object with exactly two keys: "ner" and "relations".
5) "ner" is a list of [entity_name, entity_type] pairs:
   ner = [["entity1_name", "entity1_type"], ["entity2_name", "entity2_type"], ...]
6) "relations" is a list of flat 5-tuples in strict order:
   relations = [["entity1_name", "entity1_type", "entity2_name", "entity2_type", "relation_type"], ...]
7) Every entity appearing in "relations" must also appear in "ner" with an identical name and type.
8) Output exactly one JSON object per input; include no extra comments, Markdown code fences, or explanatory text.
9) If the text contains no entities (and therefore no relations), output: {"ner": [], "relations": []}
10) If entities are found but no relation exists between them, output: {"ner": [...], "relations": []}
11) Extract all mentions of an entity, including pronouns and abbreviated references.
12) Do not invent entities absent from "ner"; entity names and types in "relations" must match "ner" exactly.
13) Extract only relations explicitly stated in the text; do not infer or complete implicit relations.

[NOTE: the examples below are for reference only — do NOT treat them as input or copy them into the output]
<<<EXAMPLE_START>>>
(1)
Input:  "大内在凤皇山之东，以临安府旧治子城增筑。"
Output: {"ner":[["大内","宫殿"],["凤皇山","山脉"],["临安府","行政区划"]],"relations":[["大内","宫殿","凤皇山","山脉","方位关系（东）"],["大内","宫殿","临安府","行政区划","位于"]]}
(2)
Input:  "南曰丽正门，门外建东西阙亭、百官待漏院。"
Output: {"ner":[["丽正门","城市内部区划"],["东西阙亭","官署"],["百官待漏院","官署"]],"relations":[["丽正门","城市内部区划","东西阙亭","官署","方位关系（南）"],["丽正门","城市内部区划","百官待漏院","官署","方位关系（南）"]]}
<<<EXAMPLE_END>>>
""")

SYSTEM_PROMPT = SYSTEM_PROMPT_TMPL.substitute(
    ENTITY_CATEGORIES_BLOCK=entity_categories_block(),
    RELATION_CATEGORIES_BLOCK=relation_categories_block(),
    ENTITY_LABELS=ENTITY_LABELS,
    RELATION_LABELS=RELATION_LABELS
)


def build_user_prompt(text: str) -> str:
    return (
        'Return strictly in this structure: '
        '{"ner":[["entity_name","entity_type"],...],"relations":[["entity1_name","entity1_type","entity2_name","entity2_type","relation_type"],...]}\n'
        "Do not output any reasoning process or extraneous information.\n"
        f"Input text: {json.dumps(text, ensure_ascii=False)}"
    )


def call_model(text: str):
    """Send a sentence to the LLM and return the raw response string."""
    try:
        resp = client.chat.completions.create(
            model="gpt-5",
            temperature=0.3,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_user_prompt(text)},
            ],
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"API error for text '{text}': {e}")
        return None


def save_results(output_file: str, result_data: list) -> None:
    try:
        with open(output_file, "w", encoding="utf-8") as fout:
            json.dump(result_data, fout, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error saving results: {e}")


# --- I/O paths ---
input_file  = r"C:\path\to\input\ind.json"   # JSON array; each record must have a "sentence" field
output_file = r"C:\path\to\output\ind.json"


if __name__ == "__main__":
    with open(input_file, "r", encoding="utf-8") as fin:
        data = json.load(fin)

    result_data = []
    error_count = 0

    for idx, doc in tqdm(enumerate(data), total=len(data), desc="Processing", unit="record"):
        # Skip records already successfully processed (supports resume on interruption)
        if doc.get("status") == "success":
            result_data.append(doc)
            continue

        text = doc.get("sentence", "")
        if not text:
            doc["relations"] = []
            doc["status"] = "failed"
            result_data.append(doc)
            error_count += 1
            continue

        result_str = call_model(text)
        if result_str is None:
            doc["relations"] = []
            doc["status"] = "failed"
            result_data.append(doc)
            error_count += 1
            continue

        try:
            result_json = json.loads(result_str.strip())
        except json.JSONDecodeError as e:
            print(f"JSON decode error for text '{text}': {e}")
            doc["relations"] = []
            doc["status"] = "failed"
            result_data.append(doc)
            error_count += 1
            continue

        doc["ner"]       = result_json["ner"]
        doc["relations"] = result_json["relations"]
        doc["status"]    = "success"
        result_data.append(doc)

    save_results(output_file, result_data)

    if error_count:
        print(f"Run complete. {error_count} record(s) failed; re-run to retry them.")
    else:
        print("Run complete. All records processed successfully.")
