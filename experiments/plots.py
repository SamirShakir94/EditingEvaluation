"""Render the validated CSV summaries to reusable 16:9 PNG figures."""
from pathlib import Path
from functools import lru_cache
import csv
import sys

from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
INK, SOFT, TEAL, RED, LIGHT = "#102d45", "#455f72", "#007a73", "#b84122", "#dce6ec"
S = 2


@lru_cache(None)
def font(size, bold):
    files = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for f in files:
        try:
            return ImageFont.truetype(f, S*size)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans")


def txt(x,y,s,size=26,color=INK,bold=False,anchor="lm"):
    f = font(size,bold)
    box = d.textbbox((x*S,y*S),s,font=f,anchor=anchor)
    assert box[0]>=0 and box[2]<=1600*S, s
    d.text((x*S,y*S),s,font=f,anchor=anchor,fill=color)


def rect(x,y,w,h,color):
    d.rectangle((S*x,S*y,S*(x+w),S*(y+h)), fill=color)


def frame(tag,title,subtitle):
    global im,d
    im = Image.new("RGB",(1600*S,900*S),"white")
    d = ImageDraw.Draw(im)
    rect(72,50,34,6,TEAL)
    txt(122,53, tag,22,TEAL,True)
    txt(70,126,title,48,INK,True)
    txt(72,194,subtitle,28,SOFT)


def finish(name,note):
    rect(72,790,1456,2,LIGHT)
    txt(72,834,note,23,SOFT)
    im.resize((2400,1350),Image.Resampling.LANCZOS).save(root/name)


def read(name):
    with (root/name).open(newline="") as f:
        return list(csv.DictReader(f))


def order_plot():
    data = read("orders.csv")
    cases = read("matched_cases.csv")
    mixed = sum(0<int(r["orders_favoring_target"])<5 for r in cases)
    frame("GPT-2 XL    /    ROME    /    COUNTERFACT",
          f"Edit order changed the outcome for {mixed} of 50 facts",
          "Each row starts from the same model and edits the same facts. Columns follow the original case order.")
    names = ["Original", "Reverse", "Shuffle 42", "Shuffle 123", "Shuffle 456"]
    for x,label,col in [(75,"Requested answer preferred",TEAL),(544,"Original answer preferred",RED)]:
        rect(x,263,22,22,col)
        txt(x+34,274,label,24,INK,True)
    txt(1518,274,"Requested",23,SOFT,True,"rm")
    for k,(name,row) in enumerate(zip(names,data)):
        y=354+k*78
        txt(74,y,name,27,INK,True)
        for j,c in enumerate(cases):
            rect(272+j*22,y-22,18,44,TEAL if c[row["order"]]=="1" else RED)
        txt(1518,y,f'{round(50*float(row["direct"]))} / 50',30,INK,True,"rm")
    for j in [0,9,19,29,39,49]:
        txt(281+j*22,732,str(j+1),22,SOFT,False,"mm")
    finish("order.png","Preference compares the mean token log probability of two candidate answers after 50 edits. Numbers on shuffles are seeds.")


def position_plot():
    data = read("position_bins.csv")
    frame("GPT-2 XL    /    ROME    /    COUNTERFACT",
          "Later edits were more likely to survive",
          "Each group contains 10 positions from each of five runs. The model was tested after all 50 edits.")
    for i, row in enumerate(data):
        y = 306 + 93*i
        txt(80, y, f'Edits {row["first"]}–{row["last"]}', 29, INK, True)
        rect(330, y-22, 985, 44, LIGHT)
        count = int(row["final_hits"])
        rect(330, y-22, 985*count/50, 44, TEAL)
        txt(1500, y, f"{count}/50   {2*count}%", 28, INK, True, "rm")
    finish("positions.png","A hit means the requested answer scored higher than the original. The same 50 facts recur across runs.")


def method_plot():
    rows = read("comparison.csv")
    frame("GPT-2 XL    /    WIKITEXT-2 RAW TEST",
          "How sequential edits affected language prediction",
          "Lower perplexity means the model predicted held-out text better. Both methods used the same 100 facts.")
    mx=max(float(r["ppl"]) for r in rows)*1.04
    for i,step in enumerate([0,10,50,100]):
        y=315+i*125
        txt(74,y,"Unedited" if step==0 else f"{step} edits",29,INK,True)
        for j,(method,col) in enumerate([("ROME",RED),("MEMIT",TEAL)]):
            row=next(r for r in rows if r["method"]==method and int(r["edits"])==step)
            value=float(row["ppl"])
            width=945*value/mx
            cy=y+44*j-22
            txt(360,cy,method,23,col,True,"rm")
            rect(380,cy-14,width,28,col)
            txt(398+width,cy,f"{value:,.2f}",25,INK,True)
    finish("perplexity.png","The same 4,080 next-token predictions were scored at each checkpoint. The sample covers 16 blocks of 256 tokens.")


def qa_plot():
    data=read("comparison.csv")
    frame("GPT-2 XL    /    COMMONSENSEQA    /    SEVEN EXAMPLES",
          "How often did the model answer correctly?",
          "Each percentage uses all 1,221 validation questions. Random choice among five answers averages 20%.")
    for i,(key,heading) in enumerate([("greedy_accuracy","Unrestricted next token"),("forced_choice_accuracy","Best of five answer letters")]):
        x=72+i*755
        txt(x,284,heading,30,INK,True)
        for col,h in enumerate(["Edits","ROME","MEMIT"]):
            txt(x+100+col*235,357,h,25,[SOFT,RED,TEAL][col],True,"rm")
        for k,step in enumerate([0,10,50,100]):
            y=435+k*90
            rect(x,y-43,643,2,LIGHT)
            txt(x+100,y,str(step),30,INK,True,"rm")
            for j,method in enumerate(["ROME","MEMIT"]):
                row=next(r for r in data if r["method"]==method and int(r["edits"])==step)
                txt(x+335+235*j,y,f"{float(row[key]):.1%}",32,INK,False,"rm")
    finish("commonsense.png","Only uppercase A–E count as valid. The unedited model chose B on 1,004 of 1,221 questions in this answer-only prompt.")


if (root/"orders.csv").exists():
    order_plot()
    position_plot()
if (root/"comparison.csv").exists():
    method_plot()
    qa_plot()


def mistral_plot():
    rows = read("mistral.csv")
    frame("MISTRAL-7B v0.1    /    ROME    /    COUNTERFACT",
          "CommonsenseQA accuracy after sequential edits",
          "Each checkpoint uses 1,221 development questions and seven worked examples. Higher accuracy is better.")
    for i, (name, color) in enumerate([("Paper, Table 2", INK), ("Our run", TEAL)]):
        x = 74 + 282*i
        rect(x, 258, 25, 18, color)
        txt(x+38, 267, name, 24, color, True)
    txt(1522, 267, "Accuracy (%)", 23, SOFT, True, "rm")
    for p in range(0, 101, 20):
        y = 670 - 3.2*p
        txt(124, y, str(p), 21, SOFT, False, "rm")
        rect(144, y, 1378, 1, LIGHT)
    for i, row in enumerate(rows):
        x = 243 + i*196
        for dx, key, color in [(-41, "paper_pct", INK), (41, "reproduced_pct", TEAL)]:
            val = float(row[key])
            h = 3.2*val
            if h:
                rect(x+dx-35, 670-h, 70, h, color)
            txt(x+dx, 648-h, f"{val:.2f}", 23, color, True, "mm")
        txt(x, 706, row["edits"], 26, INK, True, "mm")
    txt(833, 755, "Number of edits", 24, SOFT, True, "mm")
    finish("mistral.png", "Our run uses the first 100 CounterFact records and scores the last uppercase A-E. The paper's exact edit order is unknown.")


if (root/"mistral.csv").exists():
    mistral_plot()


def table2_plot():
    data = {(r["method"], int(r["edits"])): r for r in read("table2.csv")}
    base = data["Unedited", 0]
    frame("MISTRAL-7B v0.1    /    COUNTERFACT    /    COMMONSENSEQA",
          "How well did each editor preserve accuracy?",
          f'Unedited accuracy was {base["paper_pct"]}% in the paper and {base["reproduced_pct"]}% in our run. Each test covers 1,221 questions.')
    for j, step in enumerate([10, 50, 100]):
        x = 300 + j*415
        txt(x+171, 277, f"{step} edits", 31, INK, True, "mm")
        for dx, label, color in [(60, "Paper", SOFT), (190, "Ours", TEAL), (320, "Gap", SOFT)]:
            txt(x+dx, 333, label, 24, color, True, "mm")
    for i, method in enumerate(["ROME", "MEMIT", "PMET", "KN"]):
        y = 408 + i*91
        rect(72, y-45, 1456, 2, LIGHT)
        txt(76, y, method, 31, INK, True)
        for j, step in enumerate([10, 50, 100]):
            row = data[method, step]
            x = 300 + j*415
            rect(x-14, y-29, 2, 58, LIGHT)
            txt(x+60, y, row["paper_pct"]+"%", 26, INK, False, "mm")
            txt(x+190, y, row["reproduced_pct"]+"%", 27, TEAL, True, "mm")
            gap = float(row["gap_pp"])
            txt(x+320, y, f"{gap:+.2f}", 25, SOFT, False, "mm")
    txt(74, 751, "Gap is our score minus Table 2 in percentage points. Both scores are rounded to two decimal places.", 23, SOFT)
    n = data["KN", 100]["unknown_kn_targets"]
    finish("table2.png", f"KN mapped {n} of 100 target strings to an unknown token. Scores use the last uppercase A-E, including letters inside words.")


if (root/"table2.csv").exists():
    table2_plot()
