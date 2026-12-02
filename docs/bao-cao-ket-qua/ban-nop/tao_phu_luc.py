"""Build the appendix markdown (Phu luc A) from the detailed report, renumbering figures/tables."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "bao-cao-ket-qua.md"
OUT = Path(__file__).resolve().parent / "phu-luc-a.md"
lines = SRC.read_text(encoding="utf8").splitlines()

def rng(a, b):  # 1-indexed inclusive
    return lines[a - 1:b]

SECTIONS = [
    ("Kiến thức nền", [(76, 228)], "B.II"),
    ("Dữ liệu và tiền xử lý", [(288, 325)], "C.II"),
    ("Thiết kế mô hình, huấn luyện và tách ký hiệu", [(327, 396)], "C.III, C.IV"),
    ("Triển khai thực nghiệm", [(402, 430)], "D.I"),
    ("Kết quả cùng miền đầy đủ", [(435, 472)], "D.II.1"),
    ("Vai trò của các điểm chân", [(475, 480)], "D.II.1"),
    ("Phân tích các cặp ký hiệu dễ nhầm", [(483, 563)], "D.II.2"),
    ("Những trường hợp mô hình nhận diện đúng", [(566, 612)], "D.II.3"),
    ("Tổ hợp mô hình", [(615, 625)], "D.II.1"),
    ("Khả năng tổng quát khác nguồn", [(628, 664)], "D.II.3"),
    ("Độ tin cậy và ngưỡng từ chối", [(667, 694), (947, 958)], "D.II.3"),
    ("Hiệu năng triển khai", [(697, 719)], "D.II.1"),
    ("Mô hình đề xuất ở trường hợp mục tiêu", [(722, 793)], "D.II.2"),
    ("Hình ảnh minh hoạ và danh sách từ", [(901, 912), (915, 943)], "D.II"),
    ("Mã nguồn và số liệu gốc", [(961, 968)], "—"),
]

out = ["---", "title: PHỤ LỤC A. GIẢI THÍCH CHI TIẾT", "---", ""]
NUM = re.compile(r"^(#{2,6}) (?:[IVX]+\.|\d+(?:\.\d+)*\.)?\s*(.+)$")
for k, (title, parts, main_ref) in enumerate(SECTIONS, 1):
    out += [f"## A.{k}. {title}", ""] + ([f"*Bổ sung cho mục {main_ref} của báo cáo chính.*", ""] if main_ref != "—" else [])
    body = []
    for a, b in parts:
        body += rng(a, b) + [""]
    depths = sorted({len(m[1]) for l in body if (m := NUM.match(l))})
    c3 = c4 = 0
    for l in body:
        m = NUM.match(l)
        if m:
            d = depths.index(len(m[1]))
            if d == 0:
                c3 += 1; c4 = 0
                out.append(f"### A.{k}.{c3}. {m[2]}")
            else:
                c4 += 1
                out.append(f"#### A.{k}.{c3}.{c4}. {m[2]}")
        else:
            out.append(l)
    out.append("")

out += ["## TÀI LIỆU THAM KHẢO", ""] + rng(852, 896)
text = "\n".join(out)

# Renumber figures and tables in order of their captions.
fig, tab = {}, {}
for m in re.finditer(r"^\*(Hình|Bảng) (\d+)\.", text, re.M):
    d = fig if m[1] == "Hình" else tab
    d.setdefault(m[2], f"A.{len(d) + 1}")
MAIN_FIG = {"5": "4 (báo cáo chính)"}
MAIN_TAB = {"3": "1 (báo cáo chính)", "4": "— (báo cáo chính, mục C.I)"}
def sub(kind, d, other):
    def f(m):
        n = m[2]
        return f"{m[1]} {d.get(n) or other.get(n) or '??' + n}"
    return f
text = re.sub(r"(?<!mô )(?<!Mô )\b(Hình|hình) (\d+)\b", sub("Hình", fig, MAIN_FIG), text)
text = re.sub(r"\b(Bảng|bảng) (\d+)\b", sub("Bảng", tab, MAIN_TAB), text)
text = re.sub(r"(Hình|hình|Bảng) (A\.\d+)–(\d+)", lambda m: f"{m[1]} {m[2]}–{(fig if m[1].lower()=='hình' else tab).get(m[3], '??'+m[3])}", text)
text = text.replace("](bieu-do/", "](../bieu-do/").replace("](../trinh-bay-y-tuong/", "](../../trinh-bay-y-tuong/")
FIX = [
    ("phân tích ở Phần D.", "phân tích ở Phụ lục A.7."),
    ("Công thức cụ thể ở mục C.II.2.", "Công thức cụ thể ở Phụ lục A.2.2."),
    ("(công thức (3), mục C.III)", "(công thức (3), Phụ lục A.3.1)"),
    ("ở Phần C)", "ở Phụ lục A.2)"),
    ("(tích chập thời gian, mục 5)", "(tích chập thời gian, mục A.1.5)"),
    ("phân tích lỗi ở mục 3:", "phân tích lỗi ở Phụ lục A.7:"),
    ("Các cặp ở mục 3 bị", "Các cặp ở Phụ lục A.7 bị"),
    ("như ở mục 4:", "như ở Phụ lục A.8:"),
    ("(mục 3.2)", "(Phụ lục A.7.2)"),
    ("**Kết luận mục 9.**", "**Kết luận.**"),
    ("lần chấm ở mục D.I.3", "lần chấm ở Phụ lục A.4.3"),
    ("đã phân tích ở mục D.II.3", "đã phân tích ở Phụ lục A.7"),
    ("(mục D.II.9)", "(Phụ lục A.13)"),
    ("| 1,6% | 17,6% |", "| 1,6% | 17,5% |"),
    ("Phần 3 dưới đây giải thích vì sao.", "Phụ lục A.7 giải thích vì sao."),
]
for a, b in FIX:
    assert a in text, a
    text = text.replace(a, b)
OUT.write_text(text, encoding="utf8")
print(fig, tab)
