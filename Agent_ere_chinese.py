import json
import os
from typing import Dict

from tqdm import tqdm  # 导入 tqdm 库

import fsspec.implementations.webhdfs
from openai import OpenAI
from typing_extensions import List
from string import Template

# 关键：把 base_url 指向 dashscope 的兼容端点
client = OpenAI(
    api_key="",
    base_url=""
)
ENTITY_CATEGORIES: List[Dict[str, str]] = [
    {"label": "官署", "description": "古代政府办公机构。"},
    {"label": "行政区划", "description": "国家划分的管理区域，用于地方治理。"},
    {"label": "寺院", "description": "佛教宗教活动场所，供僧侣修行与信众朝拜。"},
    {"label": "祭祀场所", "description": "用于祭祀神灵或祖先的场所，含国家祭祀与民间祭祀。"},
    {"label": "交通设施", "description": "提供交通与驿传服务的设施。"},
    {"label": "学校", "description": "教育与考试机构及其内部建筑。"},
    {"label": "宫殿", "description": "皇室居住与理政场所。"},
    {"label": "园林", "description": "供游览休憩的景观区域与建筑群。"},
    {"label": "道观", "description": "道教宗教活动场所，用于奉祀神祇与仪式。"},
    {"label": "经济活动设施", "description": "进行经济活动与仓储交易的场所。"},
    {"label": "府邸宅邸", "description": "官员或富人的私人住宅，体现地位与居住文化。"},
    {"label": "山脉", "description": "自然地理中的山体与相关地貌单元。"},
    {"label": "城市内部区划", "description": "城市内部的行政或功能分区。"},
    {"label": "桥梁", "description": "跨越水域或障碍的建筑，连接交通要道。"},
    {"label": "水系", "description": "自然或人工水体。"},
    {"label": "军事设施", "description": "用于军事目的的设施与编制相关实体。"},
    {"label": "古迹", "description": "历史遗留建筑或遗址。"},
    {"label": "民居", "description": "普通百姓的居住场所。"},
    {"label": "街道", "description": "城市道路网络与相关街区名，构成城市骨架。"},
    {"label": "乡镇", "description": "基层行政区划或聚居点。"},
    {"label": "暂殡处所", "description": "王室贵族的暂时安葬之所，多设于寺院内。"},
    {"label": "水利设施", "description": "水资源管理与利用工程，保障灌溉与防洪。"},
    {"label": "市民生活", "description": "市民日常商业与娱乐活动场所。"},
    {"label": "社会福利设施", "description": "提供社会救助与福利的场所，照顾弱势群体。"}
]
RELATION_CATEGORIES: List[Dict[str, str]] = [
    {"label": "位于", "description": "表示地理实体1的地理位置在地理实体2。"},
    {"label": "旧址位于", "description": "表示一个地理实体1的旧址位于地理实体2。"},
    {"label": "改建", "description": "表示地理实体1被改建为地理实体2。"},
    {"label": "包含", "description": "表示一个地理实体1包含地理实体2，其中大的地名地理实体1，小的放在地理实体2。"},
    {"label": "隶属", "description": "表示地理实体1隶属于地理实体2。小的地名放在地理实体1，大的放在地理实体2。"},
    {"label": "别名", "description": "表示地理实体1的别名是地理实体2。"},
    {"label": "旧名", "description": "表示地理实体1的旧名是地理实体2。"},
    {"label": "更名", "description": "表示地理实体1的名称更改为地理实体2。"},
    {"label": "距离", "description": "表示地理实体1和地理实体2之间有距离关系，即文中明确描述距离多少。"},
    {"label": "迁移", "description": "表示一个地理实体1迁移到地理实体2。"},
    {"label": "相邻", "description": "表示两个地理实体相邻。"},
    {"label": "交界", "description": "表示两个地理实体的边界相交。"},
    {"label": "起点", "description": "示地理实体1的起点是地理实体2。"},
    {"label": "终点", "description": "表示地理实体1的终点是地理实体2。"},
    {"label": "交汇", "description": "表示地理实体1与地理实体2交汇在一起。"},
    {"label": "通往", "description": "表示地理实体1通往地理实体2。"},
    {"label": "方位关系（东）", "description": "表示地理实体1在地理实体2的东边。"},
    {"label": "方位关系（南）", "description": "表示地理实体1在地理实体2的南边。"},
    {"label": "方位关系（西）", "description": "表示地理实体1在地理实体2的西边。"},
    {"label": "方位关系（北）", "description": "表示地理实体1在地理实体2的北边。"},
    {"label": "方位关系（内）", "description": "表示地理实体1在地理实体2的内部。"},
    {"label": "方位关系（外）", "description": "表示地理实体1在地理实体2的外部。"},
    {"label": "方位关系（左）", "description": "表示地理实体1在地理实体2的左边。"},
    {"label": "方位关系（右）", "description": "表示地理实体1在地理实体2的右边。"},
    {"label": "方位关系（上）", "description": "表示地理实体1在地理实体2的上边。"},
    {"label": "方位关系（下）", "description": "表示地理实体1在地理实体2的下边。"},
    {"label": "方位关系（前）", "description": "表示地理实体1在地理实体2的前边。"},
    {"label": "方位关系（后）", "description": "表示地理实体1在地理实体2的后边。"},
    {"label": "方位关系（侧）", "description": "表示地理实体1在地理实体2的侧边。"},
    {"label": "方位关系（东北）", "description": "表示地理实体1在地理实体2的东北边"},
    {"label": "方位关系（东南）", "description": "表示地理实体1在地理实体2的东南边。"},
    {"label": "方位关系（西南）", "description": "表示地理实体1在地理实体2的西南边。"},
    {"label": "方位关系（西北）", "description": "表示地理实体1在地理实体2的西北边"},
    {"label": "方位关系（相对）", "description": "表示两个地理实体相对，即文中明确提到相对"}
]

ENTITY_LABELS = [c["label"] for c in ENTITY_CATEGORIES]
def entity_categories_block() -> str:
    """生成带描述的类别文本块"""
    return "\n".join([f"【{c['label']}】{c['description']}" for c in ENTITY_CATEGORIES])
RELATION_LABELS = [c["label"] for c in RELATION_CATEGORIES]
def relation_categories_block() -> str:
    """生成带描述的类别文本块"""
    return "\n".join([f"【{c['label']}】{c['description']}" for c in RELATION_CATEGORIES])

SYSTEM_PROMPT_TMPL_zero_shot = Template("""
你是中文古籍地理与机构信息抽取引擎。
我先要你对于我给定的古籍文本进行地理实体提取和关系抽取。
【合法实体类型及定义】
$ENTITY_CATEGORIES_BLOCK
【合法关系类型及定义】
$RELATION_CATEGORIES_BLOCK
【极重要的格式与约束——逐字逐句遵守】：
10.28数据集tick) 输入中的文本你要进行操作的原始文本，是古籍里面的一句话或一个段落。
3) 实体类型仅能使用以下枚举（其余一律不要生成）：$ENTITY_LABELS
4) 关系类型仅能使用以下枚举（其余一律不要生成）：$RELATION_LABELS
5) 返回结果为一个json对象，包含ner和relations两个字段。
6) ner：二层列表
   ner = [[实体1名称, 实体1类型],[实体2名称, 实体2类型], ...]
7) relations：二层列表，格式严格为【扁平 5 元组】：
   relations = [[实体1名称, 实体1类型, 实体2名称, 实体2类型, 关系类型], ...]
8) relations中不得出现ner中完全没有出现的实体，即关系抽取中的实体必然会出现实体提取这里面,同样的，类型也应当和ner里面的一致
9) 每一个对象处理后只输出一个 JSON 对象，键仅包含 "ner"、"relations" 2个；不要任何额外注释、Markdown 代码块、解释性文字。
10) 若某条 text 无实体当然也就无关系，请输出空列表：ner:[],relations:[]
11) 如果有实体但实体之间无关系，那就关系输出为空relations:[]
11) 注意实体提取是全方位的，即实体的代词或缩写，也要提取出来
【注意：下面只是一个输出格式示例】 
<<<EXAMPLE_START>>>
给定："原始文本"
输出：{"ner":[[实体1名称,实体1类型],[实体2名称,实体2类型],...],"relations":[["实体1名称","实体1类型","实体2名称","实体2类型","关系"],...]]}
<<<EXAMPLE_END>>>
""")
SYSTEM_PROMPT_TMPL_few_shot = Template("""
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
11) 注意实体提取是全方位的，即实体的代词或缩写，也要提取出来
12) 不要发明输入 ner 中不存在的新实体；relations 里的实体名称和类型必须与 ner 完全一致。
13) 若同一句中既出现空间位置又出现距离，只抽取文本里明确表达的关系，不要把隐含关系补全。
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
SYSTEM_PROMPT = SYSTEM_PROMPT_TMPL_few_shot.substitute(
    # REL_TYPES=REL_TYPES,
    # ENTITY_TYPES=ENTITY_TYPES,
    ENTITY_CATEGORIES_BLOCK=entity_categories_block(),
    RELATION_CATEGORIES_BLOCK=relation_categories_block(),
    ENTITY_LABELS=ENTITY_LABELS,
    RELATION_LABELS=RELATION_LABELS
)

def build_user_prompt(text):
    return (
        "请严格按以下结构返回："
        '{"ner":[[实体1名称,实体1类型],[实体2名称,实体2类型],...],"relations":[["实体1名称","实体1类型","实体2名称","实体2类型","关系"],...]}\n'
        "不要输出思考过程和无用信息。"
        f"原文 text：{json.dumps(text, ensure_ascii=False)}"
    )


def call_model(text):
    """非流式：拿到完整文本，便于解析为 JSON"""
    try:
        resp = client.chat.completions.create(
            model="gpt-5",
            temperature=0.3,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": build_user_prompt(text)}],
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"Error processing text {text}: {e}")
        return None


def save_partial_result(output_file, result_data):
    """将处理结果保存到文件"""
    try:
        with open(output_file, "w", encoding="utf-8") as fout:
            json.dump(result_data, fout, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error saving results: {e}")


def load_existing_data(output_file):
    """加载已处理数据，如果有的话"""
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as fout:
                return json.load(fout)
        except Exception as e:
            print(f"Error loading existing data: {e}")
            return []
    return []


input_file = r"C:\Users\Lenovo\Desktop\南宋_NLP\NLP\目前整理好的数据\目前整理好的数据\IND\gpt\few_shot\ner_span\ind.json"
output_file = r"C:\Users\Lenovo\Desktop\南宋_NLP\NLP\目前整理好的数据\目前整理好的数据\IND\gpt\few_shot\ere\ind.json"

if __name__ == "__main__":
    # 读取整个 JSON 数组
    with open(input_file, "r", encoding="utf-8") as fin:
        data = json.load(fin)  # 加载整个 JSON 数组

    # 加载已处理的数据，避免重新处理
    # existing_data = load_existing_data(output_file)

    # 新的数组来保存处理结果
    result_data = []
    error_count = 0  # 统计出错的条目数量

    # 使用 tqdm 显示进度条，遍历数据
    for idx, doc in tqdm(enumerate(data), total=len(data), desc="Processing", unit="record"):
        # 如果条目没有处理过，或者失败了，才进行处理
        if 'status' in doc:
            if doc['status'] == 'success':  # 如果已处理并成功，跳过
                result_data.append(doc)
                continue  # 跳过已成功的条目
            elif doc['status'] == 'failed':  # 如果失败，重新处理
                pass  # 继续处理
        else:  # 如果没有status字段，说明是第一次处理
            pass  # 继续处理

        text = doc.get("sentence", [])
        ner = doc.get("ner", [])
        if not text:
            doc["relations"] = []
            doc["status"] = "failed"  # 加上失败标记
            result_data.append(doc)
            error_count += 1  # 记录出错条目
            continue

        # 调用模型处理文本
        result_str = call_model(text)
        if result_str is None:
            doc["relations"] = []  # 如果出错，添加空关系
            doc["status"] = "failed"  # 设置失败状态
            result_data.append(doc)
            error_count += 1  # 记录出错条目
            continue

        # 将返回的字符串解析成 JSON 格式
        try:
            result_json = json.loads(result_str.strip())
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON for text {text}: {e}")
            doc["relations"] = []  # 解析错误，设置空关系
            doc["status"] = "failed"  # 设置失败状态
            result_data.append(doc)
            error_count += 1  # 记录出错条目
            continue

        doc["relations"] = result_json["relations"]
        doc["ner"] = result_json["ner"]
        doc["status"] = "success"  # 设置成功状态
        result_data.append(doc)

    # 保存处理结果
    save_partial_result(output_file, result_data)

    # 报告本次运行的错误情况
    if error_count > 0:
        print(f"本次运行有 {error_count} 条数据处理失败，建议重新运行这些失败的条目。")
    else:
        print("本次运行没有出错，所有数据处理成功。")
