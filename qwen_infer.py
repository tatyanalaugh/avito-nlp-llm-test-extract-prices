#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Автономный инференс Qwen3.5-9B + LoRA (шаг 8 solution.ipynb): цена торга из диалога.

Скрипт НЕ зависит ни от одной переменной или функции из других ячеек ноутбука.
Всё, что нужно (поиск числовых спанов, сборка промпта, модель, выбор лучшего кандидата,
применение порогов, запись answer.csv), находится в этом файле.

Нужно на машине с инференсом:
  * GPU с CUDA (≈ 8–10 ГБ VRAM при 4-bit; при --no-4bit ≈ 20+ ГБ);
  * pip install -U torch transformers peft bitsandbytes accelerate pandas numpy tqdm
  * доступ к Hugging Face для двух токенизаторов и базовой модели
      (Qwen/Qwen3.5-9B и DeepPavlov/rubert-base-cased-conversational);
  * папка адаптера: adapter_model.safetensors + adapter_config.json;
  * qwen_thr.json с порогами по вертикалям (см. режим calibrate ниже);
  * CSV с колонками chat_id, vertical, payload (как test.csv).

Режимы:
  predict    — инференс: CSV -> answer.csv (моделью на GPU или из готовых вероятностей npz)
  calibrate  — разовый подбор порогов -> qwen_thr.json (нужны llm_*_fold0.npz и val.csv с target;
               режим --tune-on fold0 воспроизводит ноутбук, но требует точного совпадения фолдов)

Примеры:
  python qwen_infer.py calibrate --tune-on val --val val.csv \
         --npz llm_Qwen3_5-9B_L1536_E1_F5_S42_fold0.npz --out qwen_thr.json

  # без GPU: готовые вероятности Qwen из npz
  python qwen_infer.py predict --input test.csv --from-npz llm_Qwen3_5-9B_L1536_E1_F5_S42_fold0.npz \
         --thr qwen_thr.json --output answer.csv

  # с пересчётом на GPU (адаптер + базовая модель)
  python qwen_infer.py predict --input test.csv --adapter ./adapter --thr qwen_thr.json \
         --output answer.csv --check-npz llm_Qwen3_5-9B_L1536_E1_F5_S42_fold0.npz

Из ячейки ноутбука (файл qwen_infer.py лежит рядом):
  from qwen_infer import run_inference
  ans, probs = run_inference("test.csv", "answer.csv", "./adapter", "qwen_thr.json")
"""
import argparse
import contextlib
import gc
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:                                   # tqdm необязателен
    def tqdm(x, **kw):
        return x

# ============================ ПАРАМЕТРЫ (ровно как при обучении) ============================
LLM_NAME = "Qwen/Qwen3.5-9B"
# токенизатор, которым строился бюджет контекста (build_inputs на GPU-машине в ноутбуке)
CTX_TOKENIZER = "DeepPavlov/rubert-base-cased-conversational"
CTX_BUDGET = 768            # бюджет токенов контекста (MAX_LEN на время build_inputs)
LLM_MAXLEN = 1536           # максимум токенов промпта Qwen, обрезка слева
CENTER_LEFT, CENTER_RIGHT = 300, 150
OTHER_CHARS = 300
LEFT_PER_RIGHT = 2
M_OPEN, M_CLOSE = "[ЦЕНА]", "[/ЦЕНА]"
ROLE = {True: "Продавец", False: "Покупатель"}
ALLOW_LETTER_AFTER_NUMBER = True    # используются функцией _tail из блока поиска чисел
TRIM_ABBR_DOT = True                # используется функцией _trim_end
# Слова-числа без множителя («пятьсот», «сто») считаются кандидатами, как при обучении Qwen.
# Подтверждено: так на train_clean.csv получается ровно 24557 кандидатов (как в npz['oof'], 4912 в фолде 0).
# В текущем коде ноутбука стоит фильтр «только со множителем» (23035 кандидатов) — он добавлен позже обучения.
WORDS_NEED_MULTIPLIER = False
THR_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
N_SPLITS = 5                        # для воспроизведения фолда 0 в calibrate

# ПОИСК ЧИСЕЛ И ЦЕН В ТЕКСТЕ
_ONES = {"ноль": 0, "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
         "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
         "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
         "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
         "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
         "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
         "семьсот": 700, "восемьсот": 800, "девятьсот": 900}
_PLAIN = {"полмиллиона": 500000, "полляма": 500000, "полтыщи": 500, "полтинник": 50, "полтинку": 50,
          "полтос": 50, "пятихатка": 500, "пятихатку": 500, "стольник": 100}
_FRACT = {"пол": 0.5, "полу": 0.5, "половиной": 0.5, "полтора": 1.5, "полторы": 1.5}
_MULT_WORDS = [(r"(?:миллион|мильон|млн|лям|лимон)\w*|к{2,3}", 10 ** 6),
               (r"(?:тысяч|тыщ|тыр|косар|штук[аиу])\w*", 10 ** 3),
               (r"сотк[аиу]|сотню", 10 ** 2)]


def _mult_of(tok):
    for p, m in _MULT_WORDS:
        if re.fullmatch(p, tok):
            return m
    return None


def words_to_number(s: str):
    """'два ляма' -> 2e6, 'полтора миллиона' -> 1.5e6, 'пол ляма' -> 5e5, 'две сотки' -> 200, иначе None."""
    toks = re.findall(r"[а-я]+", s.lower().replace("ё", "е"))
    total, cur, seen = 0.0, 0.0, False
    for t in toks:
        if t in _FRACT:
            cur += _FRACT[t]; seen = True
        elif t in _ONES:
            cur += _ONES[t]; seen = True
        elif _mult_of(t):
            total += (cur or 1) * _mult_of(t); cur = 0.0; seen = True
        elif t in _PLAIN:
            cur += _PLAIN[t]; seen = True
    return total + cur if seen else None


# слова-числа ищутся с границами слова, чтобы «сто» НЕ находилось внутри «стоит»
_W = "|".join(sorted(map(re.escape, list(_ONES) + list(_PLAIN) + list(_FRACT)), key=len, reverse=True))
_M = r"(?:миллион|мильон|млн|лям|лимон|тысяч|тыщ|тыр|косар|штук[аиу]|сотк[аиу])[а-я]*|кк+"
WORD_RE = re.compile(rf"(?<![а-я])(?:(?:(?:{_W})(?![а-я])\s*(?:с\s+)?)+(?:{_M})?|(?:{_M}))(?![а-я])", re.I)

NUM = r"\d{1,3}(?:[ .,]\d{3})+(?!\d)|\d+(?:[.,]\d+)?"
UNIT = (r"мил\w*\.?|млн\.?|лям\w*|лимон\w*|к{2,3}|"
        r"т(?:ыс|ыч|ыщ|ыр|ис)\w*\.?|ты(?![а-яa-z])|косар\w*|т\.?\s?р\.?|к|k|т")
CUR = r"₽|\$|€|руб(?:\.|л\w*)?|р\b\.?|рэ\b|usd|eur|долл\w*|евро|грн|юан\w*|бакс\w*"


def _tail(i):
    """[единица масштаба | голая 'м'] [валюта] + запрет буквы/цифры сразу после.
    При ALLOW_LETTER_AFTER_NUMBER=True есть пустая альтернатива: «3д» даёт кандидата «3»."""
    alt = "|" if ALLOW_LETTER_AFTER_NUMBER else ""
    return (r"(?:(?:\s*(?P<u@>" + UNIT + r")|\s*(?P<m@>мл?)(?![а-яa-z\d²³]))?"
            r"(?:\s*(?P<c@>" + CUR + r"))?(?![а-яa-z\d])" + alt + r")").replace("@", str(i))


CAND = re.compile(r"(?:(?<![а-яa-z\d])|(?<=до|от|за|по|на))(?P<n1>" + NUM + r")" + _tail(1) +
                  r"(?:\s*(?:-|–|—|до)\s*(?P<n2>" + NUM + r")" + _tail(2) + r")?", re.I)

# что точно не цена: телефоны, длинные цепочки цифр, даты, время
_MASKS = [re.compile(p) for p in (
    r"(?<!\d)(?:\+?7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)",  # телефон
    r"\d{10,}",                                                                      # телефон/VIN/карта
    r"(?<!\d)\d{1,2}[./]\d{1,2}[./]\d{2,4}(?!\d)",                                   # дата
    r"(?<!\d)\d{1,2}:\d{2}(?!\d)")]                                                  # время
# число без единицы, сразу за которым мера/порядковый суффикс: «45 м2», «10 км», «3-х», «1-комнатная»
_MEASURE_AFTER = re.compile(
    r"\s*(?:кв\.?\s?м\w*|м[2²³]?|см|мм|км|кг|л\.?\s?с\.?|лс|л|ч|сот(?:ок|ки|ка))(?![а-яa-z])"
    r"|-\s?(?:х|й|я|е|го|ком\w*)(?![а-я])|\s?[xх×]\s?\d", re.I)
_CUR_AFTER = re.compile(r"\s*(?:" + CUR + r")", re.I)
_HOMOGLYPH = {"p": "р", "k": "к", "m": "м", "t": "т", "x": "х", "c": "с"}


def _canon(s: str) -> str:
    """Приведение текста к единому формату для поиска кандидатов"""
    s = re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", s)                       # неразрывные пробелы
    s = re.sub(r"(?<=\d)[оo]+(?![а-яёa-z\d])",                               # '5оо' -> '500' (буква о вместо 0)
               lambda m: "0" * len(m.group(0)), s, flags=re.I)
    s = re.sub(r"(?<=\d)(\s?)(k{1,3}|[pmtxc])(?![a-z])",                      # латиница вместо кириллицы
               lambda m: m.group(1) + "".join(_HOMOGLYPH[c.lower()] for c in m.group(2)), s, flags=re.I)
    for rx in _MASKS:
        s = rx.sub(lambda m: "#" * len(m.group(0)), s)
    return s


def _to_float(s: str) -> float:
    s = s.replace("\u00a0", " ")
    if re.fullmatch(r"\d{1,3}(?:[ .,]\d{3})+", s):          # 1 000 000 / 1.500.000 / 300.000
        return float(re.sub(r"[ .,]", "", s))
    return float(s.replace(",", ".").replace(" ", ""))


def _unit_mult(u):
    if not u:
        return 1
    u = u.lower().rstrip(".")
    if re.fullmatch(r"к{2,3}", u):
        return 10 ** (3 * len(u))
    if re.match(r"мил|млн|лям|лимон|мл?$", u):
        return 10 ** 6
    return 10 ** 3


def _cur_kind(c):
    if not c:
        return None
    c = c.lower()
    if c.startswith(("₽", "р")):
        return "rub"
    if c.startswith(("$", "usd", "долл", "бакс")):
        return "usd"
    if c.startswith(("€", "eur", "евро")):
        return "eur"
    return "other"


def _trim_end(t: str, a: int, b: int) -> int:
    """Убирает знаки препинания в конце спана. 'т.р.' не трогаем.
    При TRIM_ABBR_DOT=False точка после буквы ('3 тыс.') остаётся частью спана."""
    if re.search(r"т\.\s?р\.$", t[a:b], re.I):
        return b
    while b > a and t[b - 1] in ".,;:!?…":
        if not TRIM_ABBR_DOT and t[b - 1] == "." and b - a >= 2 and t[b - 2].isalpha():
            break
        b -= 1
    return b


def find_numbers(s: str):
    """Цены-кандидаты (цифрами и словами) в СЫРОМ тексте s. Позиции — в исходной строке.
      start, end — спан целиком; hi_start — начало верхней границы (для не-диапазона == start);
      kind('digit'|'word'), lo, hi, scale, has_unit, is_range, ambiguous_unit, currency."""
    w = _canon(s)
    out = []
    for m in CAND.finditer(w):
        n1 = _to_float(m.group("n1"))
        n2 = _to_float(m.group("n2")) if m.group("n2") else None
        u1, u2, b1, b2 = m.group("u1"), m.group("u2"), m.group("m1"), m.group("m2")
        unit = (u2 or b2 or u1 or b1) if n2 is not None else (u1 or b1)
        cur = m.group("c2") or m.group("c1")
        top = n2 if n2 is not None else n1
        bare_m = (b2 if n2 is not None else b1) is not None or (n2 is not None and b1 is not None and not u2)
        if bare_m and top >= 100:                                   # '200 м от метро', '250 мл'
            continue
        if not unit and not cur and _MEASURE_AFTER.match(w, m.end()):   # '45 м2', '3-х', '1-комнатная'
            continue
        lo_unit = u1 or b1 or unit
        a = m.start()
        out.append(dict(start=a, end=_trim_end(s, a, m.end()), kind="digit",
                        hi_start=(m.start("n2") if n2 is not None else a),
                        lo=n1 * _unit_mult(lo_unit), hi=top * _unit_mult(unit), scale=_unit_mult(unit),
                        has_unit=bool(unit), is_range=n2 is not None,
                        ambiguous_unit=bool(bare_m), currency=_cur_kind(cur)))
    digit_spans = [(d["start"], d["end"]) for d in out]
    for m in WORD_RE.finditer(w):
        a, b = m.start(), m.start() + len(m.group(0).rstrip())
        if any(a < e and b > st for st, e in digit_spans):           
            continue
        val = words_to_number(w[a:b])
        if val is None:
            continue
        has_mult = any(_mult_of(t) for t in re.findall(r"[а-я]+", w[a:b].lower()))
        if WORDS_NEED_MULTIPLIER and not has_mult:
            continue
        cm = _CUR_AFTER.match(w, b)                                    # 'полмиллиона рублей'
        cur = _cur_kind(cm.group(0).strip()) if cm else None
        end = _trim_end(s, a, cm.end() if cm else b)
        out.append(dict(start=a, end=end, kind="word", hi_start=a, lo=val, hi=val, scale=1,
                        has_unit=has_mult, is_range=False, ambiguous_unit=False, currency=cur))
    out.sort(key=lambda d: d["start"])
    # составные суммы: '1 млн 200', '1 млн 100 тыс. рублей' -> один спан
    merged = []
    for d in out:
        p = merged[-1] if merged else None
        if (p and p["kind"] == d["kind"] == "digit" and not p["is_range"] and not d["is_range"]
                and p["scale"] >= 10 ** 6 and d["scale"] < p["scale"] and not p["currency"]
                and 0 < d["start"] - p["end"] <= 2 and w[p["end"]:d["start"]].strip() == ""):
            p["hi"] += d["hi"] if d["has_unit"] else d["hi"] * p["scale"] / 1000
            p["lo"] = p["hi"]; p["end"] = d["end"]; p["currency"] = d["currency"]
        else:
            merged.append(d)
    return merged


# ============================ ДАННЫЕ ============================
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>")      # <IMAGE>, <PERSON_NAME-#0>, ...


def read_csv_str(path: str) -> pd.DataFrame:
    """Все колонки как строки: chat_id сохраняет ведущие нули, target не превращается в NaN/float."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def messages_of(payload: str):
    """payload -> список (side, text). side=True — продавец, False — покупатель."""
    return [(bool(m.get("side")), m.get("text") or "") for m in json.loads(payload)]


def clean_msg(t: str) -> str:
    t = PLACEHOLDER.sub(lambda m: re.sub(r"-#\d+", "", m.group(0)), t)    # <PERSON_NAME-#0> -> <PERSON_NAME>
    t = re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", t)
    t = re.sub(r"\s*\n\s*", " / ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def prepare_chats(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """chat_key = <split>_<номер строки>: chat_id в данных может повторяться."""
    need = {"chat_id", "vertical", "payload"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"во входном файле нет колонок: {sorted(miss)}")
    chats = df.copy().reset_index(drop=True)
    chats["chat_key"] = [f"{split}_{i}" for i in range(len(chats))]
    return chats


def extract_candidates(chats: pd.DataFrame) -> pd.DataFrame:
    """Числовые спаны в репликах покупателя. Порядок строк и сам спан — те же, что у extract_candidates
    и candidate_offsets в ноутбуке (от порядка зависит соответствие вероятностей в .npz).
    a, b — позиции спана в исходном тексте реплики (после strip)."""
    rows = []
    for k, vert, payload in zip(chats.chat_key, chats.vertical, chats.payload):
        for i, (side, t) in enumerate(messages_of(payload)):
            if side:
                continue
            for nb in find_numbers(t):
                a, b = nb["hi_start"], nb["end"]
                seg = t[a:b]
                span = seg.strip()
                if not span:
                    continue
                a2 = a + len(seg) - len(seg.lstrip())
                rows.append((k, str(vert), i, a2, a2 + len(span), span, nb["hi"]))
    return pd.DataFrame(rows, columns=["chat_key", "vertical", "msg_idx", "a", "b", "span", "value"])


# ============================ ПРОМПТ ============================
def load_ctx_tokenizer(name: str = CTX_TOKENIZER):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.add_special_tokens({"additional_special_tokens": [M_OPEN, M_CLOSE]})
    return tok


def _tok_lens(tok, texts):
    return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]] if texts else []


def build_context_inputs(chats: pd.DataFrame, cands: pd.DataFrame, tok, max_len: int = CTX_BUDGET):
    """Запрос и контекст для каждого кандидата. Копия build_inputs из ноутбука (без финальной
    токенизации под ruBERT, которая для Qwen не используется). tok нужен только для подсчёта длин."""
    msgs_cache = {k: messages_of(p) for k, p in zip(chats.chat_key, chats.payload)}
    keys = list(pd.unique(cands.chat_key))

    # 1) все реплики (для контекста) и их длины в токенах
    chat_lines, flat = {}, []
    for k in keys:
        lines = [f"{ROLE[s]}: {clean_msg(t)[:OTHER_CHARS]}" for s, t in msgs_cache[k]]
        chat_lines[k] = lines
        flat += lines
    flat_lens = _tok_lens(tok, flat)
    chat_lens, pos = {}, 0
    for k in keys:
        n = len(chat_lines[k])
        chat_lens[k] = flat_lens[pos:pos + n]
        pos += n

    # 2) реплика кандидата с маркерами + запрос
    centers, queries = [], []
    for k, v, i, a, b, sp in zip(cands.chat_key, cands.vertical, cands.msg_idx, cands.a, cands.b, cands.span):
        side, t = msgs_cache[k][i]
        pre = "… " if a > CENTER_LEFT else ""
        post = " …" if b + CENTER_RIGHT < len(t) else ""
        centers.append(f"{ROLE[side]}: {pre}{clean_msg(t[max(0, a - CENTER_LEFT):a])} {M_OPEN} "
                       f"{clean_msg(t[a:b])} {M_CLOSE} {clean_msg(t[b:b + CENTER_RIGHT])}{post}")
        queries.append(f"{v}. Кандидат: {sp}. Реплика {i + 1} из {len(msgs_cache[k])}.")
    c_len = _tok_lens(tok, centers)
    q_len = _tok_lens(tok, queries)

    # 3) контекст вокруг реплики кандидата по бюджету токенов (2 слева : 1 справа)
    contexts = []
    for j, (k, i) in enumerate(zip(cands.chat_key, cands.msg_idx)):
        lines, lens = chat_lines[k], chat_lens[k]
        budget = max_len - 5 - q_len[j] - c_len[j]
        lo = hi = i
        while True:
            moved = False
            for step in ["L"] * LEFT_PER_RIGHT + ["R"]:
                if step == "L" and lo > 0 and lens[lo - 1] < budget:
                    lo -= 1
                    budget -= lens[lo]
                    moved = True
                elif step == "R" and hi < len(lines) - 1 and lens[hi + 1] < budget:
                    hi += 1
                    budget -= lens[hi]
                    moved = True
            if not moved:
                break
        ctx = (["…"] if lo > 0 else []) + lines[lo:i] + [centers[j]] + lines[i + 1:hi + 1] \
              + (["…"] if hi < len(lines) - 1 else [])
        contexts.append("\n".join(ctx))
    return queries, contexts


def make_prompts(queries, contexts):
    return [f"Определи максимальную цену, которую покупатель сам предложил или назвал приемлемой.\n"
            f"{q}\n\nДиалог:\n{c}\n\n"
            f"Вопрос: сумма между [ЦЕНА] и [/ЦЕНА] — это такая цена? Ответ (Да или Нет):"
            for q, c in zip(queries, contexts)]


def encode_prompts(ltok, prompts):
    ids = ltok(prompts, add_special_tokens=False)["input_ids"]
    cut = float(np.mean([len(x) > LLM_MAXLEN for x in ids])) if ids else 0.0
    lens = np.array([min(len(x), LLM_MAXLEN) for x in ids]) if ids else np.zeros(1)
    print(f"промпты: {len(ids)}, токенов в среднем {lens.mean():.0f}, обрезано слева {cut:.1%}")
    return [x[-LLM_MAXLEN:] for x in ids]            # режем слева: вопрос в конце сохраняется


# ============================ МОДЕЛЬ ============================
def _amp_dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_model(adapter_dir: str, ltok, llm_name: str = LLM_NAME, use_4bit: bool = True):
    """Базовая Qwen (4-bit NF4) -> lm_head урезан до двух строк «Да»/«Нет» -> поверх LoRA-адаптер.
    Порядок тот же, что в load_llm() при обучении; адаптер не содержит lm_head, голова собирается из базы."""
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Нужен GPU с CUDA: 4-bit (bitsandbytes) и 9B-модель на CPU не запускаются.")
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        if not os.path.exists(os.path.join(adapter_dir, f)):
            raise FileNotFoundError(f"в {adapter_dir} нет {f}")

    id_yes = ltok.encode(" Да", add_special_tokens=False)[0]
    id_no = ltok.encode(" Нет", add_special_tokens=False)[0]
    assert id_yes != id_no, "первые токены «Да» и «Нет» совпали"

    dtype = _amp_dtype()
    kw = dict(torch_dtype=dtype, device_map={"": 0})
    if use_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(llm_name, **kw)
    m.config.use_cache = False

    old = m.lm_head
    head = nn.Linear(old.in_features, 2, bias=False, device=old.weight.device, dtype=old.weight.dtype)
    head.weight.data.copy_(old.weight.data[[id_yes, id_no]])
    head.weight.requires_grad_(False)
    m.lm_head = head
    del old
    gc.collect()
    torch.cuda.empty_cache()
    return PeftModel.from_pretrained(m, adapter_dir).eval()


def predict_llm(model, ids, pad_id: int, batch_size: int = 4) -> np.ndarray:
    """Вероятность «Да» для каждого промпта: sigmoid(logit_Да − logit_Нет), левый паддинг."""
    import torch
    dev = torch.device("cuda:0")
    dtype = _amp_dtype()
    out = np.zeros(len(ids))
    order = np.argsort([len(x) for x in ids], kind="stable")
    with torch.inference_mode():
        for s in tqdm(range(0, len(order), batch_size), desc="Qwen"):
            bi = order[s:s + batch_size]
            L = max(len(ids[i]) for i in bi)
            x = np.full((len(bi), L), pad_id, dtype=np.int64)
            m = np.zeros((len(bi), L), dtype=np.int64)
            for r, i in enumerate(bi):
                n = len(ids[i])
                x[r, L - n:] = ids[i]
                m[r, L - n:] = 1
            x, m = torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev)
            with torch.autocast(device_type="cuda", dtype=dtype):
                lg = model(input_ids=x, attention_mask=m, logits_to_keep=1).logits[:, -1, :].float()
            out[bi] = torch.sigmoid(lg[:, 0] - lg[:, 1]).cpu().numpy()
    return out


# ============================ ВЫБОР КАНДИДАТА, ПОРОГИ, МЕТРИКА ============================
def dialog_top(chats, cands, prob):
    """Лучший кандидат в каждом диалоге (тай-брейк по value)."""
    c = cands[["chat_key", "span", "value"]].copy()
    c["p"] = np.asarray(prob, dtype=float)
    c = (c.sort_values(["chat_key", "p", "value"], ascending=[True, False, False])
          .drop_duplicates("chat_key").set_index("chat_key"))
    cols = ["chat_key", "vertical"] + (["target"] if "target" in chats.columns else [])
    d = chats[cols].copy().reset_index(drop=True)
    if "target" not in d:
        d["target"] = "NONE"
    d["top_span"] = d.chat_key.map(c.span)
    d["top_p"] = d.chat_key.map(c.p).fillna(-1.0)
    return d


def f1_curve(g, grid=THR_GRID):
    T = (g.target != "NONE").sum()
    above = g.top_p.to_numpy()[:, None] >= grid[None, :]
    hit = (g.top_span.to_numpy() == g.target.to_numpy())[:, None]
    P, C = above.sum(0), (above & hit).sum(0)
    return np.where(P + T > 0, 2 * C / np.maximum(P + T, 1), 1.0)


def tune_thr(d, smooth=5):
    """Порог на вертикаль: максимум сглаженной кривой F1 (как tune_thr в ноутбуке)."""
    thr = {}
    for v, g in d.groupby("vertical"):
        curve = pd.Series(f1_curve(g)).rolling(smooth, center=True, min_periods=1).mean()
        thr[v] = float(THR_GRID[int(curve.values.argmax())])
    return thr


def thresholds_for(verticals: pd.Series, thr):
    if isinstance(thr, (int, float)):
        return np.full(len(verticals), float(thr))
    t = verticals.map(thr)
    if t.isna().any():
        raise ValueError(f"в файле порогов нет вертикалей: {sorted(set(verticals[t.isna()]))}; "
                         f"есть: {sorted(thr)}")
    return t.to_numpy(dtype=float)


def apply_thresholds(d, thr):
    t = thresholds_for(d.vertical, thr)
    return np.where(d.top_p.to_numpy() >= t, d.top_span.fillna("NONE").to_numpy(), "NONE")


def score(d, pred):
    out = {}
    for v in sorted(d.vertical.unique()):
        m = (d.vertical == v).to_numpy()
        pr, tg = pred[m], d.target.to_numpy()[m]
        P, T = (pr != "NONE").sum(), (tg != "NONE").sum()
        C = ((pr != "NONE") & (pr == tg)).sum()
        out[v] = 2 * C / (P + T) if P + T else 1.0
    out["macro"] = float(np.mean(list(out.values())))
    return out


def load_thresholds(spec):
    """spec: путь к JSON {"Goods": 0.45, ...} или одно число (порог для всех вертикалей)."""
    if spec is None:
        raise SystemExit("Не заданы пороги (--thr). Получить их: режим calibrate, он создаёт qwen_thr.json.")
    if os.path.exists(str(spec)):
        with open(spec, encoding="utf-8") as f:
            return {str(k): float(v) for k, v in json.load(f).items()}
    try:
        return float(spec)
    except (TypeError, ValueError):
        raise SystemExit(f"Файл порогов не найден: {spec}. Получить его: режим calibrate.")


def save_answer(chats: pd.DataFrame, answers: pd.Series, path: str) -> None:
    """chat_id,target_price. Если chat_id повторяется, предпочитаем ответ с ценой (как в ноутбуке)."""
    ans = answers.reindex(chats.index).fillna("NONE").astype(str)
    ans = ans.where(ans.str.strip() != "", "NONE")
    out = pd.DataFrame({"chat_id": chats.chat_id.to_numpy(), "target_price": ans.to_numpy()})
    out["_has"] = out.target_price != "NONE"
    out = (out.sort_values(["chat_id", "_has"], ascending=[True, False])
              .drop_duplicates("chat_id")[["chat_id", "target_price"]])
    out.to_csv(path, index=False, encoding="utf-8")

    chk = read_csv_str(path)
    assert list(chk.columns) == ["chat_id", "target_price"], "неверный заголовок"
    assert len(chk) == chats.chat_id.nunique(), "число строк не совпадает с числом chat_id"
    assert set(chk.chat_id) == set(chats.chat_id), "chat_id не совпадают с входным файлом"
    assert (chk.target_price != "").all(), "есть пустые ответы"
    print(f"{path}: строк {len(chk)}, с ценой {int((chk.target_price != 'NONE').sum())} — проверки пройдены")


# ============================ ИНФЕРЕНС ============================
def compute_probs(chats, cands, adapter_dir, llm_name=LLM_NAME, ctx_tokenizer=CTX_TOKENIZER,
                  batch_size=4, use_4bit=True) -> np.ndarray:
    """Вероятности Qwen для всех кандидатов (порядок строк = порядок cands)."""
    if cands.empty:
        return np.zeros(0)
    from transformers import AutoTokenizer
    ctx_tok = load_ctx_tokenizer(ctx_tokenizer)
    queries, contexts = build_context_inputs(chats, cands, ctx_tok)
    del ctx_tok

    ltok = AutoTokenizer.from_pretrained(llm_name)
    if ltok.pad_token_id is None:
        ltok.pad_token = ltok.eos_token
    ids = encode_prompts(ltok, make_prompts(queries, contexts))

    model = load_model(adapter_dir, ltok, llm_name, use_4bit)
    try:
        probs = predict_llm(model, ids, ltok.pad_token_id, batch_size)
    finally:
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    return probs


def check_against_npz(probs: np.ndarray, npz_path: str, key: str) -> None:
    """Сверка с готовыми вероятностями из обучения (val/test) — проверка, что пайплайн воспроизведён."""
    ref = np.load(npz_path)[key]
    if len(ref) != len(probs):
        print(f"[!] сверка: кандидатов {len(probs)}, а в {key} из .npz — {len(ref)}. "
              f"Это другой набор данных, либо извлечение кандидатов отличается от обучающего.")
        return
    diff = np.abs(probs - ref)
    print(f"сверка с {os.path.basename(npz_path)}[{key}]: max|Δp|={diff.max():.4f}, mean|Δp|={diff.mean():.5f}, "
          f"доля |Δp|>0.05: {np.mean(diff > 0.05):.2%}, corr={np.corrcoef(probs, ref)[0, 1]:.5f}")
    if diff.max() > 0.1:
        print("[!] расхождение заметное: проверьте CTX_TOKENIZER, версии transformers/peft/bitsandbytes и 4-bit.")


def run_inference(input_csv, output_csv, adapter_dir, thr, batch_size=4, use_4bit=True,
                  llm_name=LLM_NAME, ctx_tokenizer=CTX_TOKENIZER,
                  check_npz=None, check_key="test", save_probs=None, from_npz=None, npz_key="test"):
    """input_csv (chat_id, vertical, payload) -> output_csv (chat_id, target_price).
    thr — путь к JSON с порогами по вертикалям либо число.
    from_npz — взять готовые вероятности из .npz[npz_key] вместо пересчёта моделью (GPU не нужен).
    Возвращает (ответы, вероятности кандидатов)."""
    t0 = time.time()
    thr = load_thresholds(thr)
    chats = prepare_chats(read_csv_str(input_csv), "inf")
    cands = extract_candidates(chats)
    print(f"диалогов: {len(chats)}, кандидатов: {len(cands)}")

    if from_npz:
        probs = np.load(from_npz)[npz_key].astype(float)
        if len(probs) != len(cands):
            raise SystemExit(f"в {os.path.basename(from_npz)}[{npz_key}] {len(probs)} вероятностей, а кандидатов во входном "
                             f"файле {len(cands)}: это не тот набор данных или иначе извлечены кандидаты.")
        print(f"вероятности взяты из {os.path.basename(from_npz)}[{npz_key}] (модель не запускалась)")
    else:
        probs = compute_probs(chats, cands, adapter_dir, llm_name, ctx_tokenizer, batch_size, use_4bit)
    if save_probs:
        np.save(save_probs, probs)
    if check_npz:
        check_against_npz(probs, check_npz, check_key)

    d = dialog_top(chats, cands, probs)
    ans = pd.Series(apply_thresholds(d, thr), index=chats.index)
    save_answer(chats, ans, output_csv)
    print(f"готово за {(time.time() - t0) / 60:.1f} мин")
    return ans, probs


# ============================ ПОДБОР ПОРОГОВ (разово, где есть разметка) ============================
def _cross_fit_val(dv, n_splits=5, seed=0):
    """Честная оценка при подборе порогов на val: пороги по 4/5 диалогов, оценка на оставшейся 1/5."""
    rng = np.random.default_rng(seed)
    part = rng.permutation(len(dv)) % n_splits
    pred = np.empty(len(dv), dtype=object)
    for k in range(n_splits):
        thr_k = tune_thr(dv[part != k])
        pred[part == k] = apply_thresholds(dv[part == k], thr_k)
    return score(dv, pred.astype(str))


def calibrate(npz_path, out_json, train_csv=None, val_csv=None, tune_on="fold0"):
    """Подбор порогов NONE по вертикалям (tune_thr из ноутбука).

    tune_on="fold0": как в ноутбуке — отложенная часть фолда 0 (npz['oof']). Требует train_csv и ТОЧНОГО
        воспроизведения фолда: GroupKFold ломает ничьи через np.argsort, и результат зависит от версии numpy/CPU
        той машины, где считали. Если фолд не совпал, сработает проверка AUC и расчёт остановится.
    tune_on="val": по val.csv (нужны target) и npz['val']. Вероятности val получены моделью, не видевшей val,
        так что это законная выборка для порогов. Отличается от ноутбучного способа, но воспроизводится точно."""
    z = np.load(npz_path)

    if tune_on == "fold0":
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold
        if not train_csv:
            raise SystemExit("для --tune-on fold0 нужен --train")
        df = read_csv_str(train_csv)
        if "target" not in df.columns:
            raise SystemExit(f"в {train_csv} нет колонки target")
        chats = prepare_chats(df, "train")
        cands = extract_candidates(chats)
        print(f"train: диалогов {len(chats)}, кандидатов {len(cands)} (в обучении Qwen было 24557)")
        folds = list(GroupKFold(n_splits=N_SPLITS).split(np.zeros(len(cands)), groups=cands.chat_key.to_numpy()))
        te = folds[0][1]
        if len(te) != len(z["oof"]):
            raise SystemExit(f"отложенная часть фолда 0: {len(te)} кандидатов, а в npz['oof'] — {len(z['oof'])}.")
        sub_c = cands.iloc[te].reset_index(drop=True)
        tgt = chats.set_index("chat_key").target
        label = (sub_c.span.to_numpy() == sub_c.chat_key.map(tgt).to_numpy()).astype(int)
        auc = roc_auc_score(label, z["oof"]) if 0 < label.sum() < len(label) else float("nan")
        print(f"проверка выравнивания: AUC oof-вероятностей по меткам = {auc:.4f}")
        if not auc >= 0.9:                              # nan тоже останавливает
            raise SystemExit("AUC ниже 0.9: фолд 0 воспроизведён неверно (другой порядок ничьих в GroupKFold), "
                             "oof приписан не тем кандидатам. Используйте --tune-on val или посчитайте пороги "
                             "в исходном ноутбуке, где есть переменная thr.")
        sub_chats = chats[chats.chat_key.isin(sub_c.chat_key)]
        d = dialog_top(sub_chats, sub_c, z["oof"])
        thr = tune_thr(d)
        print("пороги (отложенная часть фолда 0):", thr)
        print(f"macro F1 на отложенной части: {score(d, apply_thresholds(d, thr))['macro']:.4f}")
    else:
        if not val_csv:
            raise SystemExit("для --tune-on val нужен --val (val.csv с колонкой target)")
        vdf = read_csv_str(val_csv)
        if "target" not in vdf.columns:
            raise SystemExit(f"в {val_csv} нет колонки target")
        vch = prepare_chats(vdf, "val")
        vc = extract_candidates(vch)
        print(f"val: диалогов {len(vch)}, кандидатов {len(vc)} (в npz['val']: {len(z['val'])})")
        if len(vc) != len(z["val"]):
            raise SystemExit("число кандидатов val не совпало с npz['val']: порядок вероятностей не соответствует.")
        label = (vc.span.to_numpy() == vc.chat_key.map(vch.set_index("chat_key").target).to_numpy()).astype(int)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(label, z["val"]) if 0 < label.sum() < len(label) else float("nan")
        print(f"проверка выравнивания: AUC npz['val'] по меткам = {auc:.4f}")
        if not auc >= 0.9:
            raise SystemExit("AUC ниже 0.9: val.csv не тот, что при обучении, либо иной порядок кандидатов.")
        d = dialog_top(vch, vc, z["val"])
        thr = tune_thr(d)
        print("пороги (подобраны по val):", thr)
        ins = score(d, apply_thresholds(d, thr))
        cf = _cross_fit_val(d)
        print("macro F1 на val с этими порогами (оптимистично, пороги подобраны на тех же данных):",
              {k: round(float(v), 4) for k, v in ins.items()})
        print("честная оценка (пороги по 4/5 val, оценка на 1/5):", {k: round(float(v), 4) for k, v in cf.items()})

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(thr, f, ensure_ascii=False, indent=2)
    print(f"сохранено: {out_json}")
    return thr


# ============================ CLI ============================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="инференс: CSV -> answer.csv")
    p.add_argument("--input", required=True, help="CSV с колонками chat_id, vertical, payload")
    p.add_argument("--output", default="answer.csv")
    p.add_argument("--adapter", default="./adapter", help="папка с adapter_model.safetensors и adapter_config.json")
    p.add_argument("--thr", required=True, help="qwen_thr.json или одно число для всех вертикалей")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--no-4bit", action="store_true", help="не квантовать базу (≈20 ГБ VRAM; вероятности чуть иные)")
    p.add_argument("--ctx-tokenizer", default=CTX_TOKENIZER)
    p.add_argument("--check-npz", help="llm_*_fold0.npz для сверки вероятностей")
    p.add_argument("--check-key", default="test", choices=["val", "test"], help="какой массив из npz сверять")
    p.add_argument("--save-probs", help="сохранить вероятности кандидатов в .npy")
    p.add_argument("--from-npz", help="взять готовые вероятности из .npz вместо запуска модели (без GPU)")
    p.add_argument("--npz-key", default="test", choices=["val", "test"], help="какой массив брать из --from-npz")

    c = sub.add_parser("calibrate", help="разовый подбор порогов -> qwen_thr.json")
    c.add_argument("--npz", required=True, help="llm_*_fold0.npz")
    c.add_argument("--tune-on", choices=["fold0", "val"], default="fold0",
                   help="fold0 — как в ноутбуке (нужен --train); val — по val.csv (нужен --val)")
    c.add_argument("--train", help="train_clean.csv (для --tune-on fold0)")
    c.add_argument("--val", help="val.csv с target (для --tune-on val)")
    c.add_argument("--out", default="qwen_thr.json")

    a = ap.parse_args(argv)
    if a.cmd == "predict":
        run_inference(a.input, a.output, a.adapter, a.thr, a.batch_size, not a.no_4bit,
                      ctx_tokenizer=a.ctx_tokenizer, check_npz=a.check_npz, check_key=a.check_key,
                      save_probs=a.save_probs, from_npz=a.from_npz, npz_key=a.npz_key)
    else:
        calibrate(a.npz, a.out, a.train, a.val, a.tune_on)


if __name__ == "__main__":
    main()
