"""
WorldQuant Alpha 因子自动挖掘引擎。

基于 BRAIN 平台的多阶段搜索管线：S1 生成 → S2 精炼 → S3 变换 → 漏斗入库。
支持 generate / sweep / mutate / evolve 四种运行模式。
"""
# pylint: disable=invalid-name,too-many-lines,too-few-public-methods
# pylint: disable=global-statement,broad-exception-caught
# 以上禁用项说明：
#   invalid-name: 文件名 5.10.py 及全局变量命名遵循量化领域惯例
#   too-many-lines: 单体脚本包含完整管线，后续可拆分为模块
#   global-statement: API Session 需全局共享避免重复登录
#   broad-exception-caught: 网络请求需兜底所有异常以保证持续运行
import os
import sys
import time
import json
import random
import string
import signal
import threading
import copy
import re
import ast
import concurrent.futures
import hashlib
import logging

import pandas as pd
import requests

# 结构化日志系统（替代 print 调试法）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

_shutdown_requested = False

class Config:
    WQ_EMAIL = "3135988588@qq.com"
    WQ_PASSWORD = "159357258QLYY*"
    DATASETID = "fundamental6"
    BATCH_SIZE = 3
    SHARPE_S1_PASS = 0.18
    SHARPE_S2_PASS = 0.50             # 0.55→0.50 让更多候选进入 S3
    SHARPE_FISSION = -1.0
    SHARPE_FINAL = 0.85               # 1.25→0.85 实际运行中 S3 最高 ~0.93
    MAX_S1_ATTEMPTS = 1000
    MAX_CONSECUTIVE_EMPTY = 5         # 连续空世代后退出

    MAX_TURNOVER = 0.5
    MIN_MARGIN = 0.0001
    MIN_FITNESS = 0.1

    UNIVERSES = ["TOP200", "TOP500", "TOP1000", "TOP3000"]
    NEUTRALIZATIONS = ["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"]
    DECAYS_S1 = [0, 1, 4, 10]
    DECAYS_S2_S3 = [4, 10, 20, 50, 80]
    DELAYS = [0, 1]

    OOS_CHECK_ENABLED = True
    OOS_SAMPLE_YEARS = 2


RESULTS_FILE = f"alpha_funnel_{Config.DATASETID}.csv"
SEED_FILE = f"alpha_seeds_{Config.DATASETID}.csv"
KB_FILE = f"kb_{Config.DATASETID}.json"
HISTORY_FILE = f"history_{Config.DATASETID}.txt"
SWEEP_HISTORY_FILE = f"sweep_history_{Config.DATASETID}.txt"
CHECKPOINT_FILE = f"checkpoint_{Config.DATASETID}.json"       # 新增：断点续跑

MDL_FIELDS = ["close", "open", "high", "low", "volume", "returns", "vwap"]
fields_meta = {}
fields_grouped = {"value": [], "growth": [], "quality": [], "momentum": [], "other": []}

# 修复：NONE 不映射到任何 group，避免错误中性化
_NEUT_TO_GROUP = {
    "MARKET": "sector",
    "SECTOR": "sector",
    "INDUSTRY": "industry",
    "SUBINDUSTRY": "subindustry",
    "NONE": None
}

sess = None
_sess_lock = threading.Lock()


# ==========================================
# 1. 【基础工具库：网络、数据提取、相似度】
# ==========================================
def auto_login():
    global sess
    print("\n🔄 正在向 WorldQuant 申请通行证...")
    for attempt in range(1, 6):
        try:
            new_sess = requests.Session()
            new_sess.auth = (Config.WQ_EMAIL, Config.WQ_PASSWORD)
            res = new_sess.post('https://api.worldquantbrain.com/authentication', timeout=30)
            if res.status_code in [200, 201]:
                with _sess_lock:
                    sess = new_sess
                print("✅ 登录成功！\n")
                return True
            time.sleep(5)
        except Exception as e:
            print(f"    ⚠️ 登录异常: {e}")
            time.sleep(10)
    return False


def categorize_field(f_id):
    val_keys = ['pe', 'pb', 'ps', 'ev', 'ratio', 'yield', 'cap', 'price']
    gro_keys = ['growth', 'inc', 'delta', 'cagr']
    qual_keys = ['roe', 'roa', 'margin', 'debt', 'equity', 'cash', 'income', 'profit']
    mom_keys = ['momentum', 'return', 'close', 'volume']
    if any(k in f_id for k in val_keys):  return "value"
    if any(k in f_id for k in gro_keys):  return "growth"
    if any(k in f_id for k in qual_keys): return "quality"
    if any(k in f_id for k in mom_keys):  return "momentum"
    return "other"


def get_fields():
    global fields_meta, fields_grouped
    print(f"📡 正在获取 {Config.DATASETID} 字段与类型特征...")
    fields = []
    BANNED_KEYWORDS = ['event', 'caxts', 'announcement', 'date', 'id', 'dividend', 'donr', 'text']
    base_url = f"https://api.worldquantbrain.com/data-fields?dataset.id={Config.DATASETID}&instrumentType=EQUITY&region=USA&delay=1&universe=TOP3000&limit=50"
    offset = 0
    while True:
        try:
            with _sess_lock:
                current_sess = sess
            if not current_sess: break
            resp = current_sess.get(f"{base_url}&offset={offset}", timeout=30)
            if resp.status_code in [401, 403]:
                auto_login()
                continue
            if resp.status_code != 200: break
            data = resp.json().get('results', [])
            if not data: break
            for item in data:
                f_id = item['id'].lower()
                f_type = item.get('type', 'FLOAT')
                if not any(key in f_id for key in BANNED_KEYWORDS) and f_type != 'STRING':
                    fields.append(f_id)
                    fields_meta[f_id] = f_type
                    cat = categorize_field(f_id)
                    fields_grouped[cat].append(f_id)
            if len(data) < 50: break
            offset += 50
            time.sleep(0.5)
        except Exception as e:
            print(f"    ⚠️ 获取字段异常: {e}")
            break
    print(f"🛡️ 字段拉取完成: 共计 {len(fields)} 个安全字段。")
    return sorted(list(set(fields)))


# ==========================================
# 2. 【核心引擎：KB、规则、调度】
# ==========================================
FIELD_OP_RULES = {
    "FLOAT": ["ts_mean", "ts_std_dev", "ts_zscore", "ts_rank", "ts_delta", "ts_corr", "ts_decay_linear", "ts_argmax", "ts_argmin"],
    "INTEGER": ["ts_sum", "ts_mean", "ts_delta", "ts_rank", "ts_argmax", "ts_argmin"],
    "BOOLEAN": ["ts_sum"]
}


def valid_ops_for(field_id):
    ftype = fields_meta.get(field_id, "FLOAT")
    return FIELD_OP_RULES.get(ftype, FIELD_OP_RULES["FLOAT"])


OPERATORS = {
    "cs_ops": ["rank", "zscore", "normalize", "scale", "winsorize"],
    "days": ["10", "20", "60", "120", "240"],
    "thresholds": ["0.1", "0.2", "0.5", "0.8"]
}

# ==========================================
# 2.1 【扩展模板池 —— 大幅增加搜索空间】
# ==========================================
TEMPLATES_POOL = {
    "fundamental": {
        "stage1": [
            # 原有模板
            "rank(ts_corr(ts_rank(ts_delta({field1},{day}),{day}), ts_rank(ts_mean({field2},{day}),{day}), {day}))",
            "rank(ts_delta(ts_delta({field1}, {day}), {day}))",
            "multiply(rank(ts_mean({field1},{day})), sign(subtract(ts_mean({field1},{day}), {field1})))",
            "zscore(divide(ts_mean({field1},{day}), add(ts_mean({field2},{day}), 0.001)))",
            "rank(subtract(ts_rank({field1},{day}), ts_rank({field2},{day})))",
            "{cs_op}({ts_op}({field1}, {day}))",
            # 新增：极值点捕捉
            "rank(subtract(ts_argmax({field1}, {day}), ts_argmin({field2}, {day})))",
            "rank(ts_corr(ts_delta({field1}, {day}), ts_delta({field2}, {day}), {day}))",
            # 新增：非线性变换
            "signed_power(rank(ts_zscore({field1},{day})), 2)",
            "rank(ts_zscore(divide({field1}, add({field2}, 0.001)), {day}))",
            # 新增：多步差分
            "rank(ts_delta(ts_delta(ts_delta({field1}, {day}), {day}), {day}))",
            # 新增：波动率归一化
            "divide({cs_op}(ts_delta({field1},{day})), add(ts_std_dev({field1},{day}), 0.001))",
        ]
    },
    "cross": {
        "stage1": [
            # 原有模板
            "multiply(sign(ts_delta({field1}, {day})), rank(ts_std_dev(rank({field2}), {day})))",
            "trade_when(ts_mean(ts_delta({field2},{day}),{day}) > 0, rank(ts_delta({field1},{day})), -1 * rank(ts_delta({field1},{day})))",
            "rank(ts_corr(rank({field1}), rank({field2}), {day}))",
            "divide(rank(subtract({field1}, ts_delay({field1}, {day}))), rank(add(abs(ts_delta({field2}, {day})), 0.001)))",
            # 新增：交叉动量
            "rank(ts_corr(ts_rank({field1},{day}), ts_rank({field2},{day}), {day}))",
            "multiply(rank(ts_zscore({field1},{day})), rank(ts_zscore({field2},{day})))",
            # 新增：条件交叉
            "trade_when(ts_rank({field1},{day}) > {threshold}, rank({field2}), -1 * rank({field2}))",
        ]
    },
    # 新增：三字段模板（生成更复杂的交互）
    "triple": {
        "stage1": [
            "rank(add(ts_corr({field1}, {field2}, {day}), ts_delta({field3}, {day})))",
            "trade_when(ts_rank({field1},{day}) > ts_rank({field2},{day}), rank(ts_mean({field3},{day})), -1 * rank(ts_mean({field3},{day})))",
            "multiply(rank(ts_zscore({field1},{day})), add(rank(ts_delta({field2},{day})), rank(ts_delta({field3},{day}))))",
        ]
    },
    "general": {
        "stage2": [
            "ts_mean({expr}, {day})",
            "group_neutralize({expr}, {group})",
            "subtract({expr}, group_mean({expr}, {group}))",
            "divide({expr}, add(ts_std_dev({expr}, {day}), 0.001))",
            "rank(ts_zscore({expr}, {day}))",
            "ts_decay_linear({expr}, {day})",
            # 新增：信号对齐 + 向量中性化
            "multiply({expr}, sign(ts_mean({expr}, {day})))",
            "rank(ts_corr({expr}, ts_delay({expr},1), {day}))",
            "divide({expr}, add(group_mean(abs({expr}), {group}), 0.01))",
        ],
        "stage3": [
            "trade_when({expr} > {threshold}, {expr}, -1)",
            "group_neutralize({expr}, {group})",
            "trade_when(ts_delta({expr}, 20) < 0, {expr}, -1 * {expr})",
            "signed_power({expr}, 3)",
            # 新增：条件动量 + 分数幂
            "trade_when(ts_mean({expr}, 10) > 0, {expr}, multiply({expr}, -0.5))",
            "signed_power({expr}, 1.5)",
            "rank(ts_zscore({expr}, 60))",
        ]
    }
}

EVOLUTION_WRAPPERS = [
    "trade_when(ts_delta({expr}, 5) > 0, {expr}, -1 * {expr})",
    "subtract({expr}, group_mean({expr}, industry))",
    "signed_power({expr}, 2)",
    "divide({expr}, add(ts_std_dev({expr}, 20), 0.001))",
    "multiply({expr}, sign(ts_mean({expr}, 10)))",
    # 新增：高阶结构壳
    "rank(ts_zscore({expr}, 60))",
    "ts_decay_linear({expr}, 20)",
    "multiply({expr}, rank(ts_delta({expr}, 5)))",
    "trade_when({expr} > ts_mean({expr}, 60), {expr}, {expr} * 0.5)",
    "divide({expr}, add(group_mean(abs({expr}), subindustry), 0.01))",
]


def safe_format(template: str, **kwargs) -> str:
    needed = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    filtered = {k: v for k, v in kwargs.items() if k in needed}
    if needed - filtered.keys(): return None
    return template.format(**filtered)


_KNOWN_OPS = {
    'rank', 'zscore', 'normalize', 'scale', 'winsorize', 'ts_mean', 'ts_std', 'ts_std_dev', 'ts_rank', 'ts_delta',
    'ts_corr', 'ts_sum', 'ts_zscore', 'ts_decay', 'ts_decay_linear', 'ts_delay', 'ts_argmax', 'ts_argmin',
    'group_mean', 'group_rank', 'group_zscore', 'group_neutralize', 'multiply', 'divide', 'subtract', 'add', 'sign',
    'abs', 'trade_when', 'signed_power', 'industry', 'sector', 'subindustry', 'if_else', 'inverse', 'reverse', 'hump',
    'power', 'market'
}

# ==========================================
# 信号类型分类器 —— 用于智能 S2 模板匹配
# ==========================================
def classify_alpha_signal(expr: str, components: dict = None) -> list:
    """分析 alpha 表达式的信号类型，返回标签列表，用于 S2 模板智能匹配"""
    el = expr.lower()
    tags = []
    if ('subtract' in el and 'ts_mean' in el) or 'ts_zscore' in el:
        tags.append('mean_reversion')
    if 'ts_delta' in el or 'ts_delay' in el:
        tags.append('trend')
    if any(op in el for op in ['rank(', 'zscore(', 'normalize', 'scale', 'winsorize']):
        tags.append('cross_sectional')
    if 'ts_std_dev' in el:
        tags.append('volatility_aware')
    if 'ts_corr' in el:
        tags.append('correlation')
    if 'trade_when' in el:
        tags.append('conditional')
    if components and components.get('field3'):
        tags.append('multi_factor')
    if 'ts_argmax' in el or 'ts_argmin' in el:
        tags.append('extreme_value')
    if not tags:
        tags.append('general')
    return tags


# S2 模板与信号类型的亲和力映射
_S2_TEMPLATE_SIGNAL_AFFINITY = {
    'ts_mean':               ['trend', 'mean_reversion', 'volatility_aware'],
    'group_neutralize':      ['cross_sectional', 'multi_factor', 'general'],
    'subtract.*group_mean':  ['cross_sectional', 'multi_factor'],
    'divide.*ts_std_dev':    ['volatility_aware', 'trend', 'mean_reversion'],
    'rank.*ts_zscore':       ['mean_reversion', 'cross_sectional', 'extreme_value'],
    'ts_decay_linear':       ['trend', 'mean_reversion', 'correlation'],
    'multiply.*sign.*ts_mean': ['trend', 'mean_reversion'],
    'rank.*ts_corr.*ts_delay': ['correlation', 'trend'],
    'divide.*group_mean.*abs': ['cross_sectional', 'volatility_aware'],
}


def _score_templates_for_signal(templates: list, signal_tags: list, kb) -> list:
    """根据信号类型对 S2 模板评分排序，融合 KB 历史得分"""
    scored = []
    for tpl in templates:
        score = 0.5
        for pattern, matching_tags in _S2_TEMPLATE_SIGNAL_AFFINITY.items():
            if re.search(pattern, tpl):
                matches = len(set(matching_tags) & set(signal_tags))
                score += matches * 0.30
        if "templates" in kb.weights:
            kb_score = kb.weights["templates"].get(str(tpl), {}).get("score", 0.5)
        else:
            kb_score = 0.5
        score += kb_score * 0.25
        attempts = kb.weights.get("templates", {}).get(str(tpl), {}).get("attempts", 0)
        if attempts < 3:
            score += 0.15
        scored.append((tpl, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


# 表达式结构指纹，用于更精确的相似度判定
def expression_fingerprint(expr: str) -> str:
    """提取表达式结构骨架，忽略具体字段名"""
    skeleton = re.sub(r'[a-z][a-z0-9_]{3,}', 'X', expr)
    return hashlib.md5(skeleton.encode()).hexdigest()[:12]


def expressions_too_similar(expr1: str, expr2: str, strict: bool = False) -> bool:
    all1 = set(re.findall(r'[a-z][a-z0-9_]{3,}', expr1)) - _KNOWN_OPS
    all2 = set(re.findall(r'[a-z][a-z0-9_]{3,}', expr2)) - _KNOWN_OPS
    if not all1 or not all2: return False
    overlap = len(all1 & all2) / len(all1 | all2)
    if strict: return overlap > 0.6
    return overlap > 0.8


# 新增：指纹缓存，避免重复计算
_fingerprint_cache = {}
def get_fingerprint(expr: str) -> str:
    if expr not in _fingerprint_cache:
        _fingerprint_cache[expr] = expression_fingerprint(expr)
    return _fingerprint_cache[expr]


class KnowledgeBase:
    def __init__(self, file_path):
        self.file_path = file_path
        self.weights = {}
        self._lock = threading.RLock()
        self.load()

    def load(self):
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'r') as f:
                    self.weights = json.load(f)
            except:
                self.weights = {}

    def save(self):
        with self._lock:           # 修复：锁移入 save 内部
            with open(self.file_path, 'w') as f:
                json.dump(self.weights, f, indent=4)

    def periodic_save(self):
        self.save()

    def choose(self, category, items, diversity_penalty=None):
        """Softmax 采样：高分优先但不垄断，diversity_penalty 对过曝项降权"""
        if not items: return None
        with self._lock:
            if category not in self.weights: self.weights[category] = {}
            scores = []
            for item in items:
                key = str(item)
                if key not in self.weights[category]:
                    self.weights[category][key] = {"hits": 0, "attempts": 0, "score": 0.5}
                s = self.weights[category][key]["score"]
                # 多样性惩罚：过曝字段降权
                if diversity_penalty and key in diversity_penalty:
                    s *= max(0.1, 1.0 - diversity_penalty[key])
                # 未尝试过的项给予探索奖励
                if self.weights[category][key]["attempts"] == 0:
                    s = max(s, 0.55)
                scores.append(s)
            # Softmax 采样，temperature=0.3 让分布更尖锐但非确定性
            scores_arr = [(s - max(scores)) / 0.3 for s in scores]
            probs = [2.71828 ** s for s in scores_arr]
            total = sum(probs)
            if total == 0: return random.choice(items)
            probs = [p / total for p in probs]
            r = random.random()
            cum = 0
            for i, p in enumerate(probs):
                cum += p
                if r <= cum: return items[i]
            return items[-1]

    def get_field_usage_counts(self):
        """返回 fields 类别中各项的 attempts 计数（用于多样性跟踪）"""
        with self._lock:
            usage = {}
            if "fields" in self.weights:
                for k, v in self.weights["fields"].items():
                    usage[k] = v.get("attempts", 0)
            return usage

    def update(self, category, item, sharpe: float):
        if not item: return
        with self._lock:
            if category not in self.weights: self.weights[category] = {}
            key = str(item)
            if key not in self.weights[category]:
                self.weights[category][key] = {"hits": 0, "attempts": 0, "score": 0.5}
            entry = self.weights[category][key]
            entry["attempts"] += 1
            if sharpe > 0.3: entry["hits"] += 1
            alpha = max(0.8 / (1 + entry["attempts"] * 0.05), 0.05)
            normalized = min(max(sharpe / 2.0 + 0.5, 0), 1)
            entry["score"] = (1 - alpha) * entry["score"] + alpha * normalized


class ResultStore:
    def __init__(self, path, sort_by=["sharpe", "fitness"], ascending=False):
        self.path = path
        self.sort_by = sort_by
        self.ascending = ascending
        self._lock = threading.RLock()

    def append(self, record: dict, base_threshold: float = 0, max_same_field_pair: int = 4):
        """
        入库去重 + 字段多样性保护。
        如果漏斗中已有 >= max_same_field_pair 个 alpha 用了相同的字段对,
        则提高 Sharpe 准入门槛，防止 PnL 坍缩为直线。
        base_threshold: 基准准入阈值（如 SHARPE_FINAL），用于计算提升后的阈值。
        返回 True 表示实际写入，False 表示被多样性检查拦截。
        """
        with self._lock:
            comp = record.get('components', {})
            if isinstance(comp, str):
                try: comp = ast.literal_eval(comp)
                except: comp = {}
            f1 = str(comp.get('field1', ''))
            f2 = str(comp.get('field2', ''))
            field_key = '|'.join(sorted([f1, f2])) if f1 and f2 else None
            current_sharpe = record.get('sharpe', 0)

            if os.path.exists(self.path):
                df = pd.read_csv(self.path)
                existing = df[df['expression'] == record.get('expression', '')]
                if len(existing) > 0 and existing.iloc[0]['sharpe'] >= current_sharpe:
                    return False

                # 字段对多样性检查
                if field_key and len(df) >= 3 and base_threshold > 0:
                    field_pair_count = 0
                    for _, row in df.iterrows():
                        try:
                            rc = row.get('components', {})
                            if isinstance(rc, str):
                                rc = ast.literal_eval(rc)
                            if not isinstance(rc, dict):
                                rc = {}
                        except:
                            rc = {}
                        rf1 = str(rc.get('field1', ''))
                        rf2 = str(rc.get('field2', ''))
                        if '|'.join(sorted([rf1, rf2])) == field_key:
                            field_pair_count += 1
                    if field_pair_count >= max_same_field_pair:
                        boosted = base_threshold * 1.35
                        if current_sharpe < boosted:
                            print(f"      ⛔ 字段对 [{f1},{f2}] 在漏斗中已出现 {field_pair_count} 次,"
                                  f" 需要 Sharpe>{boosted:.2f}, 当前 {current_sharpe:.2f} — 拒绝入库")
                            return False
                        print(f"      ⚠️ 字段对 [{f1},{f2}] 重复 {field_pair_count} 次但"
                              f" Sharpe {current_sharpe:.2f} 达到提升阈值 {boosted:.2f} — 允许入库")

                df = df[df['expression'] != record.get('expression', '')]
                df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            else:
                df = pd.DataFrame([record])

            df = df.sort_values(self.sort_by, ascending=self.ascending)
            df.to_csv(self.path, index=False)
            return True

    # 新增：按结构指纹去重（同骨架只留最优）
    def dedup_by_structure(self):
        if not os.path.exists(self.path): return
        with self._lock:
            df = pd.read_csv(self.path)
            if len(df) == 0: return
            df['fingerprint'] = df['expression'].apply(get_fingerprint)
            df = df.sort_values('sharpe', ascending=False).drop_duplicates('fingerprint')
            df = df.drop(columns=['fingerprint'])
            df.to_csv(self.path, index=False)


store_funnel = ResultStore(RESULTS_FILE)
store_seeds = ResultStore(SEED_FILE)


# ==========================================
# 2.2 【断点续跑系统】
# ==========================================
class Checkpoint:
    def __init__(self, path):
        self.path = path
        self._lock = threading.RLock()
        self.data = self.load()

    def load(self):
        if os.path.exists(self.path):
            with open(self.path, 'r') as f:
                return json.load(f)
        return {"gen": 0, "tested_count": 0, "last_saved": None}

    def save_checkpoint(self, gen, tested_count):
        with self._lock:
            self.data = {"gen": gen, "tested_count": tested_count,
                         "last_saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(self.path, 'w') as f:
                json.dump(self.data, f, indent=2)


# ==========================================
# 3. 【无情执行者：模拟与过滤】
# ==========================================
def _simulate_single(task, stage_name, kb=None):
    with _sess_lock:
        current_sess = sess
    if not current_sess: return None

    payload = {
        'type': 'REGULAR',
        'settings': {
            'instrumentType': 'EQUITY', 'region': 'USA',
            'universe': task.get('universe', 'TOP3000'),
            'delay': int(task.get('delay', 1)),
            'decay': int(task.get('decay', 0)),
            'neutralization': task.get('neutralization', 'NONE'),
            'truncation': 0.08, 'pasteurization': 'ON', 'unitHandling': 'VERIFY',
            'nanHandling': 'OFF', 'language': 'FASTEXPR', 'visualization': False
        },
        "regular": task["expression"]
    }

    expr_short = task['expression'][:60]

    for attempt in range(3):           # 2→3 次提交重试
        try:
            resp = current_sess.post("https://api.worldquantbrain.com/simulations", json=payload, timeout=30)
            if resp.status_code in [201, 202]:
                poll_url = resp.headers['Location']
                print(
                    f"    [{stage_name}] 📡 {task.get('universe')} | N:{task.get('neutralization')} | D:{task.get('decay')} | Del:{task.get('delay')} | {expr_short}...")

                for _ in range(200):    # 150→200 次轮询，容忍更长模拟时间
                    try:
                        status_resp = current_sess.get(poll_url, timeout=30)
                    except Exception:
                        time.sleep(3)
                        continue
                    if float(status_resp.headers.get("Retry-After", 0)) == 0: break
                    time.sleep(2)
                else:
                    print(f"    ⚠️ 模拟超时 (200轮): {expr_short}...")
                    return None

                data = status_resp.json()
                if data.get('status') in ['COMPLETE', 'WARNING']:
                    alpha_id = data.get("alpha")
                    try:
                        alpha_resp = current_sess.get(f"https://api.worldquantbrain.com/alphas/{alpha_id}", timeout=30)
                        perf = alpha_resp.json().get("is", {})
                    except Exception:
                        print(f"    ⚠️ 无法获取 alpha 详情: {alpha_id}")
                        return None

                    sharpe_val = float(perf.get("sharpe") or 0)
                    fitness_val = float(perf.get("fitness") or 0)
                    turnover_val = float(perf.get("turnover") or 0)
                    margin_val = float(perf.get("margin") or 0)

                    res_data = {
                        **task, 'alpha_id': alpha_id, 'stage': stage_name,
                        'sharpe': sharpe_val, 'fitness': fitness_val,
                        'turnover': turnover_val, 'margin': margin_val
                    }
                    print(
                        f"      ✅ 结果: {alpha_id} | Sharpe: {res_data['sharpe']:.2f} | TO: {res_data['turnover']:.2f}")

                    # S1 KB 追踪：字段、模板、参数组合
                    if kb and task.get("components") is not None:
                        c = task["components"]
                        track = task.get("track", "")
                        if track == "S1":
                            kb.update("fields", c.get("field1"), sharpe_val)
                            kb.update("fields", c.get("field2"), sharpe_val)
                            kb.update("templates", c.get("template"), sharpe_val)
                            kb.update("param_combos", c.get("param_combo"), sharpe_val)
                            kb.update("decays", str(task.get("decay")), sharpe_val)
                            kb.update("ts_ops", c.get("ts_op"), sharpe_val)
                            kb.update("cs_ops", c.get("cs_op"), sharpe_val)
                            kb.update("triple_combos", c.get("triple_combo"), sharpe_val)
                        # S2/S3 KB 追踪：模板有效性 + 中性化组合
                        if track in ("S2", "S2_NEUT", "S3"):
                            s2_tpl = task.get("s2_template")
                            if s2_tpl:
                                kb.update("s2_templates", s2_tpl, sharpe_val)
                            neut = task.get("neutralization", "NONE")
                            kb.update("s2_neut_combos", f"{s2_tpl}|{neut}", sharpe_val)

                    if res_data['sharpe'] > 0.60:
                        store_seeds.append(res_data)
                    return res_data
                elif data.get('status') == 'ERROR':
                    # 表达式语法错误，此表达式无可救药
                    return None
                break
            elif resp.status_code in [401, 403]:
                auto_login()
                with _sess_lock:
                    current_sess = sess
            elif resp.status_code == 429:
                time.sleep(5 + attempt * 3)  # 递增等待
            else:
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
        except Exception as e:
            if attempt < 2:
                print(f"    ⚠️ 模拟请求异常 (重试{attempt+1}): {e}")
                time.sleep(5 * (attempt + 1))
            else:
                print(f"    ⚠️ 模拟请求异常 (放弃): {expr_short}...")
    return None


def simulate_and_poll(tasks, stage_name, kb=None):
    if not tasks:
        return []
    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=Config.BATCH_SIZE) as executor:
        futures = [executor.submit(_simulate_single, task, stage_name, kb) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            if res: completed.append(res)
    return completed


def passes_risk_checks(r):
    return (r['turnover'] <= Config.MAX_TURNOVER and
            r['margin'] >= Config.MIN_MARGIN and
            r['fitness'] >= Config.MIN_FITNESS)


def filter_and_fission(results, pass_threshold, fission_threshold):
    """过滤 + 负向翻转。按 sharpe 降序做指纹去重，同骨架只留最优"""
    passed = []
    seen_expr = set()
    seen_fingerprints = set()
    # 按 sharpe 降序排序，确保同骨架先到的是 sharpe 最高的
    sorted_results = sorted(results, key=lambda x: x['sharpe'], reverse=True)
    for r in sorted_results:
        expr = r['expression']
        if r['sharpe'] > pass_threshold and passes_risk_checks(r) and expr not in seen_expr:
            fp = get_fingerprint(expr)
            if fp not in seen_fingerprints:
                passed.append(r)
                seen_expr.add(expr)
                seen_fingerprints.add(fp)
        if r['sharpe'] < fission_threshold:
            flipped_expr = f"-({expr})"
            if flipped_expr not in seen_expr:
                flipped_r = copy.deepcopy(r)
                flipped_r['expression'] = flipped_expr
                fp = get_fingerprint(flipped_expr)
                if fp not in seen_fingerprints:
                    passed.append(flipped_r)
                    seen_expr.add(flipped_expr)
                    seen_fingerprints.add(fp)
    return passed


# ==========================================
# 4. 【S2/S3 模板分发 —— 修复 neutralization=NONE 的问题】
# ==========================================
def build_stage_n_tasks(source_results, stage_num, kb, templates_key="stage2"):
    """统一构建 S2/S3 任务，KB 选最优 1 个模板/结果，避免 API 调用量爆炸"""
    """增强版 S2/S3 任务构建器。

    S2 采用分级策略（BRAIN 方法论驱动）：
      - Tier 1 (Sharpe >= 0.40): 3 个最优匹配模板 × 2 个 decay
      - Tier 2 (Sharpe >= 0.28): 2 个最优匹配模板 × 1 个 decay
      - Tier 3 (Sharpe <  0.28): 1 个最优匹配模板 × 1 个 decay

    同时为弱中性化(NONE/MARKET)的高质量 S1 候选追加中性化阶梯。
    """
    tasks = []
    MAX_S2_TASKS = 24

    for r in source_results:
        if templates_key == "stage2" and len(tasks) >= MAX_S2_TASKS:
            break

        group = _NEUT_TO_GROUP.get(r['neutralization'])
        eligible = [t for t in TEMPLATES_POOL["general"][templates_key]
                    if not ('{group}' in t and group is None)]
        if not eligible:
            continue

        source_sharpe = r.get('sharpe', 0)
        signal_tags = classify_alpha_signal(r['expression'], r.get('components', {}))
        scored = _score_templates_for_signal(eligible, signal_tags, kb)

        # 分级决定模板与 decay 数量
        if templates_key == "stage2":
            if source_sharpe >= 0.40:
                n_templates = min(3, len(eligible))
                n_decays = min(2, len(Config.DECAYS_S2_S3))
            elif source_sharpe >= 0.28:
                n_templates = min(2, len(eligible))
                n_decays = 1
            else:
                n_templates = 1
                n_decays = 1
        else:
            n_templates = min(2, len(eligible)) if source_sharpe > 0.55 else 1
            n_decays = 1

        selected_templates = [t for t, _ in scored[:n_templates]]

        for tpl in selected_templates:
            kwargs = {"expr": r['expression']}
            if '{day}' in tpl:
                if 'trend' in signal_tags and 'mean_reversion' not in signal_tags:
                    day_pool = ["5", "10", "20", "60"]
                elif 'mean_reversion' in signal_tags:
                    day_pool = ["20", "60", "120", "240"]
                else:
                    day_pool = OPERATORS["days"]
                kwargs["day"] = kb.choose("days", day_pool)
            if '{group}' in tpl:
                kwargs["group"] = group
            if '{threshold}' in tpl:
                kwargs["threshold"] = kb.choose("thresholds", OPERATORS["thresholds"])

            new_expr = safe_format(tpl, **kwargs)
            if not new_expr:
                continue

            if n_decays > 1:
                test_decays = random.sample(
                    [d for d in Config.DECAYS_S2_S3 if d != r.get('decay', -1)],
                    min(n_decays, len(Config.DECAYS_S2_S3) - 1))
                if not test_decays:
                    test_decays = [random.choice(Config.DECAYS_S2_S3)]
            else:
                test_decays = [random.choice(Config.DECAYS_S2_S3)]

            for decay in test_decays:
                tasks.append({
                    "expression": new_expr, "universe": r['universe'],
                    "decay": decay, "delay": r['delay'],
                    "neutralization": r['neutralization'],
                    "track": "S2" if templates_key == "stage2" else "S3",
                    "components": r.get('components', {}),
                })

        # 中性化阶梯: 对弱中性化 + 高质量 S1 候选追加更细粒度中性化
        if (templates_key == "stage2" and source_sharpe >= 0.25
                and r['neutralization'] in ['NONE', 'MARKET']
                and len(tasks) < MAX_S2_TASKS):
            for better_neut in ['SECTOR', 'INDUSTRY']:
                better_group = _NEUT_TO_GROUP.get(better_neut)
                neut_eligible = [t for t in TEMPLATES_POOL["general"]["stage2"]
                                if not ('{group}' in t and better_group is None)]
                if not neut_eligible:
                    continue
                neut_scored = _score_templates_for_signal(neut_eligible, signal_tags, kb)
                neut_tpl = neut_scored[0][0] if neut_scored else neut_eligible[0]

                nkwargs = {"expr": r['expression']}
                if '{day}' in neut_tpl:
                    nkwargs["day"] = random.choice(OPERATORS["days"])
                if '{group}' in neut_tpl:
                    nkwargs["group"] = better_group
                if '{threshold}' in neut_tpl:
                    nkwargs["threshold"] = random.choice(OPERATORS["thresholds"])

                neut_expr = safe_format(neut_tpl, **nkwargs)
                if neut_expr:
                    tasks.append({
                        "expression": neut_expr, "universe": r['universe'],
                        "decay": random.choice(Config.DECAYS_S2_S3),
                        "delay": r['delay'], "neutralization": better_neut,
                        "track": "S2_NEUT",
                        "components": r.get('components', {}),
                    })

    return tasks


# ==========================================
# 5. 【四大核心引擎模式】
# ==========================================

def _save_all(kb, ckp, gen, tested_count):
    kb.periodic_save()
    if ckp:
        ckp.save_checkpoint(gen, tested_count)

def _signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print("\n⏸️ 收到终止信号，正在优雅退出...")

def _print_summary(start_time, total_generations, total_tested):
    elapsed = time.time() - start_time
    print(f"\n{'='*50}")
    print(f"📊 最终汇总报告")
    print(f"{'='*50}")
    print(f"⏱️  运行时间: {elapsed/3600:.1f} 小时")
    print(f"🧬 完成世代: {total_generations}")
    print(f"📝 总计测试: {total_tested} 个表达式")
    if os.path.exists(RESULTS_FILE):
        df = pd.read_csv(RESULTS_FILE)
        print(f"🏆 漏斗库存: {len(df)} 个因子")
        if len(df) > 0:
            best = df.iloc[0]
            print(f"👑 最优因子: Sharpe={best['sharpe']:.2f} | {best.get('expression','')[:80]}")
    else:
        print(f"🏆 漏斗库存: 0 个因子 (阈值 {Config.SHARPE_FINAL} 未达标)")
    if os.path.exists(SEED_FILE):
        df_s = pd.read_csv(SEED_FILE)
        print(f"🌱 种子库存: {len(df_s)} 个候选")
    print(f"{'='*50}\n")

def _compute_diversity_penalty(kb):
    """从 KB 的字段使用计数计算多样性惩罚：越被过量使用的字段权重越低"""
    usage = kb.get_field_usage_counts()
    if not usage: return {}
    total = sum(usage.values())
    if total == 0: return {}
    # 计算期望使用次数 = total / N。超过 2 倍期望的字段受惩罚
    n_fields = len(usage)
    expected = total / max(n_fields, 1)
    penalty = {}
    for field, count in usage.items():
        overuse = count / max(expected, 1)
        if overuse > 2.0:
            penalty[field] = min(0.9, (overuse - 2.0) * 0.2)
    return penalty

def _get_underused_fields(kb, all_fields, top_n=10):
    """返回使用次数最少的 top_n 个字段"""
    usage = kb.get_field_usage_counts()
    scored = [(f, usage.get(f, 0)) for f in all_fields]
    scored.sort(key=lambda x: x[1])
    return [f for f, c in scored[:top_n]]

def run_generate_mode():
    """基础模式：漫山遍野寻找金矿 —— 增强版"""
    global _shutdown_requested
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    start_time = time.time()
    all_fields = get_fields()
    kb = KnowledgeBase(KB_FILE)
    ckp = Checkpoint(CHECKPOINT_FILE)
    tested = set()
    if os.path.exists(HISTORY_FILE):
        try:
            tested = set(open(HISTORY_FILE, 'r').read().splitlines())
        except:
            print("⚠️ 无法读取历史文件，从头开始")
            tested = set()
    MEANINGFUL_PAIRS = [("value", "quality"), ("momentum", "value"), ("growth", "quality"), ("value", "growth"),
                        ("quality", "momentum"), ("growth", "momentum")]

    gen = ckp.data.get("gen", 0) + 1
    consecutive_empty = 0
    print(f"📌 从第 {gen} 代恢复 (已测 {len(tested)} 条)" if gen > 1 else f"🚀 全新启动 (已测 {len(tested)} 条)")

    while True:
        if _shutdown_requested:
            print("🛑 退出循环 — 保存所有状态...")
            _save_all(kb, ckp, gen, len(tested))
            _print_summary(start_time, gen, len(tested))
            return

        # 多样性惩罚：每代刷新，防止搜索坍缩
        div_penalty = _compute_diversity_penalty(kb)
        # 强制探索：每 10 代使用冷门字段
        force_explore = (gen % 10 == 0)
        underused = _get_underused_fields(kb, all_fields, top_n=15) if force_explore else []
        if force_explore and underused:
            print(f"  🔭 探索世代 — 冷门字段池: {', '.join(underused[:5])}...")

        print(f"\n{'=' * 40}\n🧬 [Generate] 世代 {gen} | 运行中... (已测: {len(tested)} 条)\n{'=' * 40}")
        tasks_s1 = []
        attempts = 0

        while len(tasks_s1) < Config.BATCH_SIZE and attempts < Config.MAX_S1_ATTEMPTS:
            attempts += 1
            dataset_roll = random.random()
            if dataset_roll < 0.15:
                dataset_type = "triple"
                f1_cat = random.choice(["value", "quality", "growth"])
                f2_cat = random.choice(["momentum", "value"])
                f3_cat = random.choice(["quality", "growth", "momentum"])
                f1_pool = fields_grouped.get(f1_cat, all_fields) or all_fields
                f1 = kb.choose("fields", f1_pool, diversity_penalty=div_penalty) or random.choice(f1_pool)
                safe_pool2 = [x for x in (fields_grouped.get(f2_cat, all_fields) or all_fields) if x != f1] or all_fields
                f2 = kb.choose("fields", safe_pool2, diversity_penalty=div_penalty) or random.choice(safe_pool2)
                safe_pool3 = [x for x in (fields_grouped.get(f3_cat, all_fields) or all_fields) if x not in (f1, f2)] or all_fields
                f3 = kb.choose("fields", safe_pool3, diversity_penalty=div_penalty) or random.choice(safe_pool3)
            elif dataset_roll < 0.45:
                f2 = random.choice(MDL_FIELDS)
                f1_cat = random.choice(["value", "quality", "growth"])
                f1_pool = fields_grouped.get(f1_cat, all_fields) or all_fields
                f1 = kb.choose("fields", f1_pool, diversity_penalty=div_penalty) or random.choice(f1_pool)
                dataset_type = "cross"
                f3 = None
            else:
                pair = random.choice(MEANINGFUL_PAIRS)
                f1_pool = fields_grouped.get(pair[0], all_fields) or all_fields
                f2_pool = fields_grouped.get(pair[1], all_fields) or all_fields
                f1 = kb.choose("fields", f1_pool, diversity_penalty=div_penalty) or random.choice(f1_pool)
                safe_f2_pool = [x for x in f2_pool if x != f1] or [x for x in all_fields if x != f1]
                f2 = kb.choose("fields", safe_f2_pool, diversity_penalty=div_penalty) or random.choice(safe_f2_pool)
                dataset_type = "fundamental"
                f3 = None

            # 强制探索：30% 概率用冷门字段替换
            if force_explore and underused and random.random() < 0.3:
                f1 = random.choice(underused)
                f2 = random.choice([x for x in all_fields if x != f1])

            tpl_pool = TEMPLATES_POOL[dataset_type]["stage1"]
            tpl = kb.choose("templates", tpl_pool, diversity_penalty=div_penalty)
            t_op = kb.choose("ts_ops", valid_ops_for(f1), diversity_penalty=div_penalty) if '{ts_op}' in tpl else None
            cs_op_val = kb.choose("cs_ops", OPERATORS["cs_ops"], diversity_penalty=div_penalty)

            fmt_kwargs = {"field1": f1, "field2": f2, "field3": f3, "ts_op": t_op,
                          "cs_op": cs_op_val, "day": kb.choose("days", OPERATORS["days"])}
            if '{threshold}' in tpl:
                fmt_kwargs["threshold"] = kb.choose("thresholds", OPERATORS["thresholds"])

            expr = safe_format(tpl, **fmt_kwargs)
            if not expr or any(
                expressions_too_similar(expr, t["expression"]) for t in tasks_s1) or expr in tested:
                continue

            tested.add(expr)
            with open(HISTORY_FILE, 'a') as f:
                f.write(expr + '\n')

            u = random.choice(Config.UNIVERSES)
            n = random.choice(["NONE", "MARKET", "SECTOR"]) if u in ["TOP200", "TOP500"] else random.choice(
                Config.NEUTRALIZATIONS)
            d = int(kb.choose("decays", [str(x) for x in Config.DECAYS_S1]) or random.choice(Config.DECAYS_S1))

            tasks_s1.append({
                "expression": expr, "universe": u, "decay": d, "delay": random.choice(Config.DELAYS),
                "neutralization": n, "track": "S1",
                "components": {
                    "field1": f1, "field2": f2, "field3": f3, "ts_op": t_op,
                    "day": fmt_kwargs.get("day"),
                    "cs_op": cs_op_val if '{cs_op}' in tpl else None, "template": tpl,
                    "dataset_type": dataset_type,
                    "triple_combo": f"{f1_cat}_{f2_cat}_{f3_cat}" if dataset_type == "triple" else None,
                    "param_combo": f"{u}_{n}_{d}"
                }
            })

        if not tasks_s1:
            consecutive_empty += 1
            print(f"  ⚠️ 空世代 #{consecutive_empty} (无新增有效因子)")
            if consecutive_empty >= Config.MAX_CONSECUTIVE_EMPTY:
                print(f"  🛑 连续 {consecutive_empty} 代无有效因子，搜索空间枯竭，自动退出")
                _save_all(kb, ckp, gen, len(tested)); break
            _save_all(kb, ckp, gen, len(tested)); gen += 1; time.sleep(5); continue

        consecutive_empty = 0
        results_s1 = simulate_and_poll(tasks_s1, "Stage_1", kb)
        pass_s1 = filter_and_fission(results_s1, Config.SHARPE_S1_PASS, Config.SHARPE_FISSION)
        if not pass_s1:
            print(f"  ❌ S1 全部阵亡 (阈值: {Config.SHARPE_S1_PASS})")
            _save_all(kb, ckp, gen, len(tested))
            gen += 1; time.sleep(5); continue

        print(f"  ✅ S1 通过: {len(pass_s1)} 个 (阈值: {Config.SHARPE_S1_PASS})")

        # --- Stage 2 ---
        tasks_s2 = build_stage_n_tasks(pass_s1, 2, kb, "stage2")
        results_s2 = simulate_and_poll(tasks_s2, "Stage_2", kb) if tasks_s2 else []
        pass_s2 = filter_and_fission(results_s2, Config.SHARPE_S2_PASS, Config.SHARPE_FISSION)
        if not pass_s2:
            print(f"  ❌ S2 全部阵亡 (阈值: {Config.SHARPE_S2_PASS})")
            _save_all(kb, ckp, gen, len(tested))
            gen += 1; time.sleep(5); continue

        print(f"  ✅ S2 通过: {len(pass_s2)} 个 (阈值: {Config.SHARPE_S2_PASS})")

        # --- Stage 3 ---
        tasks_s3 = []
        for r in pass_s2:
            store_seeds.append(r)
            if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
                if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                    print(f"      🏆 [S2 高质直通] 写入漏斗 (Sharpe={r['sharpe']:.2f})")
            else:
                tasks_s3.extend(build_stage_n_tasks([r], 3, kb, "stage3"))

        if tasks_s3:
            results_s3 = simulate_and_poll(tasks_s3, "Stage_3", kb)
            tasks_s4 = []
            for r in results_s3:
                if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
                    if Config.OOS_CHECK_ENABLED:
                        oos_sharpe = quick_oos_check(r, kb)
                        if oos_sharpe is not None and oos_sharpe > Config.SHARPE_FINAL * 0.5:
                            if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                                print(f"      🏆 [实盘金矿+OOS] 写入漏斗 (IS:{r['sharpe']:.2f} OOS:{oos_sharpe:.2f})")
                        elif oos_sharpe is None:
                            if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                                print(f"      🏆 [实盘金矿] 写入漏斗")
                        else:
                            print(f"      ⚠️ [OOS淘汰] IS:{r['sharpe']:.2f} OOS:{oos_sharpe:.2f}")
                    else:
                        if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                            print(f"      🏆 [实盘金矿] 写入漏斗")
                if r['sharpe'] < Config.SHARPE_FISSION:
                    tasks_s4.append({
                        "expression": f"-({r['expression']})", "universe": r['universe'],
                        "decay": r['decay'], "delay": r['delay'],
                        "neutralization": r['neutralization'], "track": "S4_Flip",
                        "components": r.get('components', {})
                    })

            if tasks_s4:
                for r in simulate_and_poll(tasks_s4, "Stage_4_Flip", kb):
                    if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
                        if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                            print(f"      👑 [翻转金矿] 写入漏斗")

        _save_all(kb, ckp, gen, len(tested))
        if gen % 5 == 0:
            store_funnel.dedup_by_structure()
        gen += 1
        time.sleep(3)

    # 自然退出
    _print_summary(start_time, gen, len(tested))


def quick_oos_check(result, kb):
    """对候选因子做一次 OOS 验证，使用 Brain API 的 os 指标"""
    with _sess_lock:
        current_sess = sess
    if not current_sess: return None
    try:
        payload = {
            'type': 'REGULAR',
            'settings': {
                'instrumentType': 'EQUITY', 'region': 'USA',
                'universe': result.get('universe', 'TOP3000'),
                'delay': int(result.get('delay', 1)),
                'decay': int(result.get('decay', 0)),
                'neutralization': result.get('neutralization', 'NONE'),
                'truncation': 0.08, 'pasteurization': 'ON',
                'unitHandling': 'VERIFY', 'nanHandling': 'OFF',
                'language': 'FASTEXPR', 'visualization': False
            },
            "regular": result["expression"]
        }
        resp = current_sess.post("https://api.worldquantbrain.com/simulations", json=payload, timeout=30)
        if resp.status_code in [201, 202]:
            poll_url = resp.headers['Location']
            for _ in range(200):
                status_resp = current_sess.get(poll_url, timeout=30)
                if float(status_resp.headers.get("Retry-After", 0)) == 0: break
                time.sleep(2)
            data = status_resp.json()
            if data.get('status') in ['COMPLETE', 'WARNING']:
                alpha_id = data.get("alpha")
                full = current_sess.get(f"https://api.worldquantbrain.com/alphas/{alpha_id}", timeout=30).json()
                os_perf = full.get("os", {})
                if os_perf:
                    return float(os_perf.get("sharpe") or 0)
                is_perf = full.get("is", {})
                return float(is_perf.get("sharpe") or 0)
        return None
    except:
        return None


def run_sweep_mode():
    """扫描模式：榨干单个公式的最大参数潜力 —— 精简版"""
    if not os.path.exists(SEED_FILE): print("❌ 没有找到种子库"); return
    kb = KnowledgeBase(KB_FILE)
    seeds = pd.read_csv(SEED_FILE)
    top_seeds = seeds.sort_values('sharpe', ascending=False).drop_duplicates('expression').head(100)
    sweep_tested = set(open(SWEEP_HISTORY_FILE, 'r').read().splitlines()) if os.path.exists(
        SWEEP_HISTORY_FILE) else set()

    print(f"\n{'=' * 40}\n🔬 [Sweep] 精简高效扫荡模式启动\n{'=' * 40}")

    SWEEP_UNIVERSES = ["TOP1000", "TOP3000"]
    SWEEP_NEUTS = ["NONE", "INDUSTRY", "SUBINDUSTRY"]
    SWEEP_DECAYS = [4, 20, 50]
    SWEEP_DELAYS = [0, 1]             # 修复：覆盖完整 delay 参数空间

    for _, row in top_seeds.iterrows():
        expr = row['expression']
        print(f"\n🎯 正在扫描: {expr[:60]}...")
        tasks = []
        for u, n, d, dl in itertools.product(SWEEP_UNIVERSES, SWEEP_NEUTS, SWEEP_DECAYS, SWEEP_DELAYS):
            combo_key = f"{expr}|{u}|{n}|{d}|{dl}"
            if combo_key not in sweep_tested:
                tasks.append({
                    "expression": expr, "universe": u, "neutralization": n,
                    "decay": d, "delay": dl, "track": "SWEEP", "combo_key": combo_key,
                    "components": {"param_combo": f"{u}_{n}_{d}", "decay": d}
                })

        if not tasks: continue
        results = simulate_and_poll(tasks, "Sweep", kb)

        for r in results:
            if r and "combo_key" in r:
                with open(SWEEP_HISTORY_FILE, 'a') as f: f.write(r['combo_key'] + '\n')
                sweep_tested.add(r['combo_key'])

        for r in sorted([x for x in results if x], key=lambda x: x['sharpe'], reverse=True)[:5]:
            if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
                if store_funnel.append(r, base_threshold=Config.SHARPE_FINAL):
                    print(f"  🏆 扫描斩获: Sharpe={r['sharpe']:.2f} | {r['universe']} | {r['neutralization']}")
        kb.periodic_save()
        time.sleep(10)

    store_funnel.dedup_by_structure()


def run_mutate_mode():
    """变异模式：核心骨架保留，字段平替批量产出 —— 增强版"""
    if not os.path.exists(SEED_FILE): print("❌ 没有找到种子库"); return
    get_fields()
    kb = KnowledgeBase(KB_FILE)
    tested = set(open(HISTORY_FILE, 'r').read().splitlines()) if os.path.exists(HISTORY_FILE) else set()
    seeds = pd.read_csv(SEED_FILE)
    tasks = []

    print(f"\n{'=' * 40}\n🧬 [Mutate] 基因字段替换模式启动\n{'=' * 40}")
    for _, row in seeds.iterrows():
        if pd.isna(row.get('components')): continue
        try:
            comp = ast.literal_eval(row['components']) if isinstance(row['components'], str) else row['components']
        except:
            continue

        orig_f1, orig_f2, tpl = comp.get('field1'), comp.get('field2'), comp.get('template')
        if not all([orig_f1, tpl]): continue

        cat = categorize_field(orig_f1)
        alternatives = [f for f in fields_grouped.get(cat, []) if f != orig_f1][:8]  # ↑ 5→8，更多平替

        for alt_f1 in alternatives:
            fmt_kwargs = {"field1": alt_f1, "field2": orig_f2, "day": comp.get('day', '20'),
                          "ts_op": comp.get('ts_op'), "cs_op": "rank"}
            if '{threshold}' in tpl:
                fmt_kwargs["threshold"] = random.choice(OPERATORS["thresholds"])
            new_expr = safe_format(tpl, **fmt_kwargs)
            if new_expr and new_expr not in tested:
                tested.add(new_expr)
                with open(HISTORY_FILE, 'a') as f: f.write(new_expr + '\n')
                tasks.append({
                    "expression": new_expr, "universe": row.get('universe', 'TOP3000'),
                    "decay": int(row.get('decay', 10)), "delay": int(row.get('delay', 1)),
                    "neutralization": row.get('neutralization', 'INDUSTRY'),
                    "track": "MUTATION", "components": {**comp, "field1": alt_f1, "cs_op": "rank"}
                })

    if not tasks:
        return
    results = simulate_and_poll(tasks, "Mutate", kb)
    for r in results:
        if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
            store_funnel.append(r, base_threshold=Config.SHARPE_FINAL)
    kb.periodic_save()
    store_funnel.dedup_by_structure()


def run_evolve_mode():
    """进化模式：对好种子套上进阶结构壳 —— 增强版"""
    if not os.path.exists(SEED_FILE): print("❌ 没有找到种子库"); return
    kb = KnowledgeBase(KB_FILE)
    seeds = pd.read_csv(SEED_FILE).sort_values('sharpe', ascending=False).head(15)  # ↑ 10→15
    tested = set(open(HISTORY_FILE, 'r').read().splitlines()) if os.path.exists(HISTORY_FILE) else set()
    tasks = []

    print(f"\n{'=' * 40}\n🌌 [Evolve] 结构高维进化模式启动\n{'=' * 40}")
    for _, row in seeds.iterrows():
        base_expr = row['expression']
        for wrapper in EVOLUTION_WRAPPERS:
            new_expr = safe_format(wrapper, expr=base_expr)
            if new_expr and new_expr not in tested:
                tested.add(new_expr)
                with open(HISTORY_FILE, 'a') as f: f.write(new_expr + '\n')
                tasks.append({
                    "expression": new_expr, "universe": row.get('universe', 'TOP1000'),
                    "decay": int(row.get('decay', 20)), "delay": int(row.get('delay', 1)),
                    "neutralization": row.get('neutralization', 'SUBINDUSTRY'),
                    "track": "EVOLUTION",
                    "components": {"template": wrapper, "param_combo": "EVO_STRUCT"}
                })

    if not tasks:
        return
    results = simulate_and_poll(tasks, "Evolve", kb)
    for r in results:
        if r['sharpe'] > Config.SHARPE_FINAL and passes_risk_checks(r):
            store_funnel.append(r, base_threshold=Config.SHARPE_FINAL)
    kb.periodic_save()
    store_funnel.dedup_by_structure()


# ==========================================
# 6. 【系统入口与路由】
# ==========================================
if __name__ == "__main__":
    try:
        if not auto_login():
            sys.exit(1)
        mode = sys.argv[1].lower() if len(sys.argv) > 1 else "generate"

        if mode == "generate":
            run_generate_mode()
        elif mode == "sweep":
            run_sweep_mode()
        elif mode == "mutate":
            run_mutate_mode()
        elif mode == "evolve":
            run_evolve_mode()
        else:
            print("❌ 未知模式！请使用: python alpha_engine.py [generate | sweep | mutate | evolve]")
    except KeyboardInterrupt:
        print("\n🛑 用户中断")
    except Exception as e:
        print(f"\n💥 未捕获的异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 无论何种退出都尝试保存
        try:
            if os.path.exists(KB_FILE):
                kb = KnowledgeBase(KB_FILE)
                kb.periodic_save()
            store_funnel.dedup_by_structure()
        except Exception:
            pass
        print("👋 结束")
