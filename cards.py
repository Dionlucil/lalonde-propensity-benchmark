import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; SL="#7a8aa6"
SRC="Data: NSW and PSID samples, Dehejia and Wahba, users.nber.org/~rdehejia/data"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12.5,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
res=pd.read_csv("results_summary.csv",index_col=0); bal=pd.read_csv("balance_smd.csv",index_col=0)

f=card(1,"Can observational data recover\na randomised result?","A job-training trial, with its control group swapped for survey data.")
for x,big,small in [(65,"185","treated workers\nin the NSW trial"),(385,"2,490","comparison people\nfrom the PSID survey"),(735,"-$15,205","naive gap in 1978\nearnings, same treated")]:
    T(f,x,330,big,38 if x<700 else 34,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.2,0.2,0.74,0.30]); labs={"age":"age","education":"education","black":"Black","hispanic":"Hispanic","married":"married","nodegree":"no degree","re74":"earnings 1974","re75":"earnings 1975"}
v=bal["SMD before"]; y=np.arange(len(v))[::-1]; a.barh(y,v.values,color=[OR if abs(x)>.1 else SL for x in v.values],height=.6)
a.set_yticks(y,[labs[k] for k in v.index],fontsize=13); a.axvline(0,color=INK,lw=.8); a.set_xlabel("standardised mean difference, treated minus PSID",fontsize=13)
T(f,65,955,"The trial's own randomised controls give +$1,794. Can reweighting\nthe survey sample get back to it?",17.5)
save(f,"card1_question")

f=card(2,"Method and equations","Propensity scores, weighting and matching for the ATT.")
def H(y,s_): T(f,65,y,s_,19.5,OR,"bold")
H(250,"Target and assumptions"); T(f,65,312,r"$\mathrm{ATT}=E[Y(1)-Y(0)\mid T=1],\quad Y(0)\perp T\mid X,\quad 0<e(x)<1$",23)
H(385,"Propensity score and balance"); T(f,65,448,r"$e(x)=P(T=1\mid X=x)$, logistic;  $\mathrm{SMD}=(\bar x_1-\bar x_0)/\sqrt{(s_1^2+s_0^2)/2}$",21)
H(545,"Weighting for the treated"); T(f,65,612,r"$w_i=\hat e(x_i)/(1-\hat e(x_i)),\quad \hat\tau_{\mathrm{IPW}}=\bar Y_{1}-\sum_{T_i=0}w_iY_i\,/\sum_{T_i=0}w_i$",21.5)
H(705,"Doubly robust"); T(f,65,780,r"$\hat\tau_{\mathrm{AIPW}}=\overline{(Y-\hat m_0)}_{1}-\sum_{T_i=0}w_i(Y_i-\hat m_0)\,/\sum_{T_i=0}w_i$",21.5)
T(f,65,890,"Also tried: regression adjustment and 1-nearest-neighbour matching on logit e(x).\nIntervals: 1,000 bootstrap draws that refit the propensity model each time.",17.5,INK)
T(f,65,975,"Benchmark: difference in means in the randomised trial (185 treated, 260 control).",14.5,GREY)
save(f,"card2_equations")

f=card(3,"Estimates vs the randomised benchmark","Effect on 1978 earnings, US dollars, with 95% bootstrap intervals.")
order=["naive difference","regression adjustment","IPW (ATT weights)","doubly robust (AIPW)","propensity matching (1-NN)","randomised benchmark"]
nm=["Naive difference","Regression adjustment","IPW","Doubly robust","Matching (1-NN)","Randomised benchmark"]
r=res.loc[order]; yy=np.arange(len(r))[::-1]; a=axes(f,[0.3,0.27,0.65,0.49])
cols=[SL]*5+[OR]; a.hlines(yy,r.ci_low,r.ci_high,color=cols,lw=4); a.scatter(r.estimate,yy,color=cols,s=90,zorder=3)
a.axvline(res.loc["randomised benchmark","estimate"],color=OR,ls="--",lw=1.2); a.axvline(0,color=INK,lw=.8)
a.set_yticks(yy,nm,fontsize=13.5); a.set_xlim(-18000,5500); a.set_xticks([-15000,-10000,-5000,0,5000],["-15k","-10k","-5k","0","5k"])
for yv,(e_,lo,hi) in zip(yy,zip(r.estimate,r.ci_low,r.ci_high)): a.text(min(hi+400,5300) if e_>-5000 else hi+400,yv+.28,f"{e_:,.0f}",fontsize=12.5,color=INK,ha="left" if e_>-5000 else "left")
T(f,65,860,"Adjusted intervals all cover the benchmark, but they are wide\nand the weighting estimates lean on few people.",17.5,NAVY,"bold")
T(f,65,965,"The naive PSID comparison is -$15,205 and its interval excludes the benchmark.",14.5,GREY)
save(f,"card3_estimates")

f=card(4,"Results","Adjustment moves the estimate from -$15,205 to near the benchmark.")
T(f,690,262,"estimate, $",16,GREY,ha="right"); T(f,1015,262,"95% interval",16,GREY,ha="right")
for y_,n_,k in [(320,"Randomised benchmark","randomised benchmark"),(372,"Inverse-probability weighting","IPW (ATT weights)"),(424,"Doubly robust","doubly robust (AIPW)"),(476,"Matching (1-NN)","propensity matching (1-NN)"),(528,"Regression adjustment","regression adjustment")]:
    T(f,65,y_,n_,19.5); T(f,690,y_,f"{res.loc[k,'estimate']:,.0f}",22,NAVY,"bold","right"); T(f,1015,y_,f"{res.loc[k,'ci_low']:,.0f} to {res.loc[k,'ci_high']:,.0f}",17,NAVY,"bold","right")
T(f,65,615,"Weighting cut the largest SMD from 1.84 to 0.25, but the 2,490\nPSID weights have an effective sample size of about 10.",18.5,OR,"bold")
T(f,65,735,"Limits: one dataset and one outcome year. The benchmark interval\n(558 to 3,161) is itself wide. Most PSID people look nothing like the\ntreated, and ignorability cannot be checked. Estimates shifted by up\nto about $1,000 when I changed the propensity model or the sample.",16,GREY)
T(f,65,950,"github.com/Dionlucil/lalonde-propensity-benchmark",22,NAVY,"bold")
save(f,"card4_results")
