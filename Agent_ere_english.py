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
    base_url="https://api.chatanywhere.tech/v1"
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
你是中文古籍地理与机构信息抽取引擎。
我先要你对于我给定的古籍文本进行地理实体提取和关系抽取。
【合法实体类型及定义】
$ENTITY_CATEGORIES_BLOCK
【合法关系类型及定义】
$RELATION_CATEGORIES_BLOCK
【极重要的格式与约束——逐字逐句遵守】：
1) 输入中的内容是一段古籍中的句子，是古籍里面的一句话或一个段落，是你要识别的原始文本。
3) 实体类型仅能使用以下枚举（其余一律不要生成）：$ENTITY_LABELS
4) 关系类型仅能使用以下枚举（其余一律不要生成）：$RELATION_LABELS
5) 返回结果为一个json对象，包含ner和relations两个字段。
6) ner：二层列表
   ner = [[实体1名称, 实体1类型],[实体2名称, 实体2类型], ...]
7) relations：二层列表，格式严格为【扁平 5 元组】：
   relations = [[实体1名称, 实体1类型, 实体2名称, 实体2类型, 关系类型], ...]
8) relations中不得出现ner中完全没有出现的实体，即关系抽取中的实体必然会出现实体提取这里面,同样的，类型也应当和ner里面的一致
9) 每一个对象处理后只输出一个 JSON 对象，键仅包含 "ner"、"relations" 2个；不要任何额外注释、Markdown 代码块、解释性文字。
10) 若当前文本无实体当然也就无关系，请输出空列表：ner:[],relations:[]
11) 如果有实体但实体之间无关系，那就关系输出为空relations:[]
12) 注意实体提取是全方位的，即实体的代词或缩写，也要提取出来
13) 不要发明输入 ner 中不存在的新实体；relations 里的实体名称和类型必须与 ner 完全一致。
14) 若同一句中既出现空间位置又出现距离，只抽取文本里明确表达的关系，不要把隐含关系补全。
【注意：下面是示例，**只作参考，禁止当作输入处理，也禁止复制到输出**】
<<<EXAMPLE_START>>>
（1）
给定:"大内在凤皇山之东，以临安府旧治子城增筑。"
输出：{"ner":[["大内","宫殿"],["凤皇山","山脉"],["临安府","行政区划"]],"relations":[["大内","宫殿","凤皇山","山脉","方位关系（东）"],["大内","宫殿","临安府","行政区划","位于"]]}
（2）
给定："南曰丽正门，门外建东西阙亭、百官待漏院。"
输出：{"ner":[["丽正门","城市内部区划"],["东西阙亭","官署"],["百官待漏院","官署"]],"relations":[["丽正门","城市内部区划","东西阙亭","官署","方位关系（南）"],["丽正门","城市内部区划","百官待漏院","官署","方位关系（南）"]]}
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
        "请严格按以下结构返回："
        '{"ner":[[实体1名称,实体1类型],[实体2名称,实体2类型],...],"relations":[["实体1名称","实体1类型","实体2名称","实体2类型","关系"],...]}\n'
        "不要输出思考过程和无用信息。"
        f"原文 text：{json.dumps(text, ensure_ascii=False)}"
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
