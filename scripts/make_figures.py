"""Regenerate the journal figures from released aggregate data (no EPC records)."""
from pathlib import Path
import argparse,json,os,hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
from PIL import Image

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--font-dir',type=Path,help='Directory containing licensed Times New Roman TTF files if not installed system-wide.')
 parser.add_argument('--output-dir',type=Path,default=ROOT/'figures')
 parser.add_argument('--dpi',type=int,default=1000)
 args=parser.parse_args()
 if args.dpi<500:parser.error('Use at least 500 dpi; this release uses 1000 dpi.')
 if args.font_dir:
  for p in args.font_dir.glob('*.ttf'):fm.fontManager.addfont(str(p))
 try:fontfile=fm.findfont(fm.FontProperties(family='Times New Roman'),fallback_to_default=False)
 except ValueError as exc:raise SystemExit('Times New Roman is required. Install a licensed copy or provide --font-dir; no fallback font will be substituted.') from exc
 plt.rcParams.update({'font.family':'Times New Roman','font.size':9.5,'axes.labelsize':10,'axes.titlesize':10.5,'xtick.labelsize':9,'ytick.labelsize':9.5,'legend.fontsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,'figure.constrained_layout.use':True,'figure.constrained_layout.h_pad':.10,'figure.constrained_layout.w_pad':.08,'savefig.facecolor':'white','axes.unicode_minus':True})
 BLUE='#155E80';ORANGE='#BE5B21';GREEN='#2A775F';GRAY='#555555'
 D=ROOT/'figures/data';R=ROOT/'submission_revision/results'
 for fmt in ['png','pdf']:(args.output_dir/fmt).mkdir(parents=True,exist_ok=True)
 exported=[]
 def save(fig,name,title):
  fig.canvas.draw()
  # Text must stay on the page; axis/legend placement is also visually reviewed.
  renderer=fig.canvas.get_renderer();outside=[];undrawn_ticks=set()
  for ax in fig.axes:
   for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
    for tick in axis.get_major_ticks():
     if not min(lim)-1e-10 <= tick.get_loc() <= max(lim)+1e-10:
      undrawn_ticks.update([tick.label1,tick.label2])
  for text in fig.findobj(matplotlib.text.Text):
   if text not in undrawn_ticks and text.get_visible() and text.get_text().strip():
    b=text.get_window_extent(renderer)
    if b.x0 < -2 or b.y0 < -2 or b.x1 > fig.bbox.width+2 or b.y1 > fig.bbox.height+2:outside.append(text.get_text())
  if outside:raise RuntimeError('Text outside page in '+name+': '+repr(outside))
  pdf=args.output_dir/'pdf'/(name+'.pdf');png=args.output_dir/'png'/(name+'.png')
  fig.savefig(pdf,metadata={'Title':title,'Author':'Irish BER reliability study team','Subject':'Journal figure generated from aggregate study outputs'},facecolor='white')
  fig.savefig(png,dpi=args.dpi,facecolor='white')
  with Image.open(png) as im:im.convert('RGB').save(png,dpi=(args.dpi,args.dpi),optimize=True)
  exported.append({'id':name,'title':title,'width_inches':float(fig.get_size_inches()[0]),'height_inches':float(fig.get_size_inches()[1]),'png_dpi':args.dpi,'font':'Times New Roman','pdf':'pdf/'+pdf.name,'png':'png/'+png.name})
  plt.close(fig);print(name,flush=True)
 def box(ax,x,y,w,h,text):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.006',facecolor='#F5F7F8',edgecolor=BLUE,lw=.8))
  ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9.2,linespacing=1.3)
 def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':GRAY,'lw':.9})

 fig=plt.figure(figsize=(7.48,6.65),layout='none');ax=fig.add_axes([.02,.02,.96,.96]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 box(ax,.25,.89,.50,.085,'Archived EPC records\nn = 709,056')
 box(ax,.25,.75,.50,.085,'Primary Existing ratings\nn = 656,882');arrow(ax,(.5,.89),(.5,.835))
 box(ax,.015,.55,.305,.13,'Cork, Dublin, Galway\n257,863 complete-SA records\n37,161 missing-SA records')
 box(ax,.37,.55,.61,.13,'Development counties\n361,858 records\n277,172 complete SA + 84,686 missing SA')
 arrow(ax,(.4,.75),(.17,.68));arrow(ax,(.62,.75),(.67,.68))
 box(ax,.015,.325,.305,.155,'Frozen geographic transfer\nSame model and Platt map\nMissing-SA sensitivity\nreported separately')
 box(ax,.37,.325,.61,.155,'Original five-role allocation\nModel development: 193,913\nProbability / conformal calibration: 27,744 / 27,775\nInternal test: 27,740\nOutcome-balanced allocation; empirical coverage')
 arrow(ax,(.17,.55),(.17,.48));arrow(ax,(.67,.55),(.67,.48))
 box(ax,.015,.075,.46,.17,'Separate temporal fits\nRolling updates: 2018-2021\nFrozen model through 2017\n2018 calibration; tests in 2019-2021\nAreas may recur across years')
 box(ax,.525,.075,.455,.17,'Controlled sensitivities\nFresh outcome-independent allocation\nMatched weighted / unweighted fits\nModel and calibration-map updates\nTemporal and class-specific coverage')
 arrow(ax,(.53,.325),(.245,.245));arrow(ax,(.80,.325),(.75,.245))
 ax.text(.5,.018,'Separate nested LOCO fits evaluate all 26 counties.',ha='center',fontsize=9)
 save(fig,'Figure_1_study_design','Study design and evaluation populations')

 curves=pd.read_csv(D/'precision_recall_curves.csv');bins=pd.read_csv(D/'calibration_bins.csv');metrics=json.loads((D/'internal_metrics.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(7.48,3.55))
 for model,color,ls in [('XGBoost',BLUE,'-'),('Logistic regression',GREEN,'--'),('Shallow tree',ORANGE,'-.')]:
  g=curves[curves.model==model];axes[0].plot(g.recall,g.precision,color=color,ls=ls,label=f'{model} ({metrics["average_precision"][model]:.3f})')
 axes[0].axhline(metrics['minority_prevalence'],color=GRAY,ls=':',label='Minority prevalence')
 axes[0].set(xlabel='Recall for B2 or better',ylabel='Precision',xlim=(0,1),ylim=(0,1.02),title='(a) Minority precision-recall');axes[0].legend(loc='lower left',frameon=False)
 for label,color,marker in [('Raw',ORANGE,'s'),('Platt',BLUE,'o')]:
  g=bins[bins['map']==label];axes[1].plot(g.predicted,g.observed,color=color,marker=marker,ms=4,label=label)
 axes[1].plot([0,.6],[0,.6],color=GRAY,ls=':',label='Ideal')
 axes[1].set(xlabel='Mean predicted P(B2 or better)',ylabel='Observed minority fraction',xlim=(0,.6),ylim=(0,.6),title='(b) Probability calibration');axes[1].legend(frameon=False)
 save(fig,'Figure_2_internal_reliability','Internal discrimination and probability calibration')

 fig,ax=plt.subplots(figsize=(7.48,2.8));bars=ax.barh(['B2 or better\nA1-B2; class 0','Below B2\nB3-G; class 1'],[22902,633980],color=[GREEN,BLUE],height=.52)
 for b,n in zip(bars,[22902,633980]):ax.text(n+10000,b.get_y()+b.get_height()/2,f'{n:,} ({n/656882:.2%})',va='center',fontsize=10)
 ax.set(xlim=(0,800000),xlabel='Existing-rating EPC records');ax.set_xticks([0,200000,400000,600000],['0','200,000','400,000','600,000']);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 save(fig,'Figure_S1_class_composition','Historical target and class composition')

 loco=pd.read_csv(R/'all_26_counties_calibration.csv').sort_values('macro_pr_auc');y=np.arange(len(loco))
 fig,ax=plt.subplots(figsize=(7.48,6.8));ax.scatter(loco.macro_pr_auc,y,color=BLUE,s=20,label='Macro AP');ax.scatter(loco.pr_auc_B2_or_better,y,color=ORANGE,marker='D',s=18,label='Minority AP')
 ax.set_yticks(y,loco.held_out_county);ax.axvline(.9239,ls=':',color=BLUE,lw=.8);ax.axvline(.8481,ls=':',color=ORANGE,lw=.8)
 ax.set(xlabel='Average precision',xlim=(.76,1));ax.grid(axis='x',alpha=.18);ax.legend(loc='lower right',frameon=False)
 save(fig,'Figure_S2_county_discrimination','Nested leave-one-county-out discrimination')

 internal=pd.read_csv(ROOT/'outputs/ber_b2/stage_03_uncertainty/sa_code_grouped/conformal_cluster_simultaneous_coverage_exact.csv')
 ext=pd.read_csv(ROOT/'outputs/ber_b2/stage_04_external_counties/pre_specified/external_county_cluster_simultaneous_coverage_exact.csv').set_index('eval_county').loc[['Cork','Dublin','Galway']]
 cov=pd.concat([internal,ext],ignore_index=True);v=cov.cluster_simultaneous_coverage.to_numpy();lo=cov.wilson_ci_lower_95.to_numpy();hi=cov.wilson_ci_upper_95.to_numpy();y=np.arange(4)
 fig,ax=plt.subplots(figsize=(7.48,2.9));ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',ms=4,color=BLUE,capsize=3)
 ax.set_yticks(y,['Internal test','Cork','Dublin','Galway']);ax.invert_yaxis();ax.axvline(.9,ls=':',color=GRAY)
 ax.set(xlim=(.80,.95),xlabel='Simultaneous cluster coverage (95% Wilson interval)');ax.grid(axis='x',alpha=.15)
 for value,i in zip(v,y):ax.text(.944,i,f'{value:.3f}',va='center',ha='right',fontsize=9)
 save(fig,'Figure_S3_cluster_coverage','Original simultaneous cluster coverage')

 sh=pd.read_csv(D/'shap_summary.csv').nlargest(12,'mean_abs_shap').iloc[::-1]
 pi=pd.read_csv(D/'permutation_summary.csv').set_index('feature_group').reindex(sh.feature_group)
 names={'GroundFloorArea(sq m)':'Reported floor area','HSMainSystemEfficiency':'Main-heating efficiency','HeatSystemControlCat':'Heating controls','UValueWall':'Wall U-value','HSSupplSystemEff':'Supplementary-heating efficiency','UValueFloor':'Floor U-value','UValueRoof':'Roof U-value','WHMainSystemEff':'Water-heating efficiency','UValueWindow':'Window U-value','WallArea':'Wall area','LowEnergyLightingPercent':'Low-energy lighting','WindowArea':'Window area','ManuLossFactorAvail':'Manufacturer loss factor','SHRenewableResources':'Renewable heating resources'}
 fig,axes=plt.subplots(1,2,figsize=(7.48,4.4),sharey=True);y=np.arange(len(sh))
 axes[0].barh(y,sh.mean_abs_shap,color=BLUE,xerr=[sh.mean_abs_shap-sh.q025_abs_shap,sh.q975_abs_shap-sh.mean_abs_shap],error_kw={'lw':.6,'capsize':2})
 axes[0].set_yticks(y,[names.get(x,x) for x in sh.feature_group]);axes[0].set(xlabel='Mean absolute SHAP',title='(a) SHAP importance')
 axes[1].barh(y,pi.mean_macro_pr_auc_drop,color=ORANGE,xerr=[pi.mean_macro_pr_auc_drop-pi.q025_drop,pi.q975_drop-pi.mean_macro_pr_auc_drop],error_kw={'lw':.6,'capsize':2})
 axes[1].set(xlabel='Decrease in macro AP',title='(b) Grouped permutation')
 save(fig,'Figure_S4_model_interpretation','Grouped model interpretation')

 loco=loco.sort_values('held_out_county');y=np.arange(26);fig,axes=plt.subplots(1,3,figsize=(7.48,6.8),sharey=True)
 for ax,col,title,ideal in zip(axes,['calibration_intercept','calibration_slope','brier_score'],['(a) Intercept','(b) Slope','(c) Brier score'],[0,1,None]):
  ax.scatter(loco[col],y,color=BLUE,s=17);ax.set_title(title);ax.grid(axis='x',alpha=.18)
  if ideal is not None:ax.axvline(ideal,color=GRAY,ls=':',lw=.8)
 axes[0].set_yticks(y,loco.held_out_county);axes[0].invert_yaxis()
 save(fig,'Figure_S5_county_calibration','Raw calibration across all 26 county holdouts')

 temp=pd.read_csv(R/'temporal_factorial_metrics.csv');cov=pd.read_csv(R/'temporal_conformal.csv',dtype={'class_label':str})
 fig=plt.figure(figsize=(7.48,6.1));grid=fig.add_gridspec(2,2);a=fig.add_subplot(grid[0,:]);b=fig.add_subplot(grid[1,0]);c=fig.add_subplot(grid[1,1])
 labels={'frozen_model_anchor_map':'Frozen model + anchor map','frozen_model_recent_map':'Frozen model + recent map','updated_model_anchor_map':'Updated model + anchor map','updated_model_recent_map':'Updated model + recent map'}
 for (arm,g),color,marker,ls in zip(temp.groupby('model'),[BLUE,ORANGE,GREEN,GRAY],['o','s','^','D'],['-','--','-.',':']):
  g=g.sort_values('test_year');a.plot(g.test_year,g.brier_score,color=color,marker=marker,ms=4,ls=ls,label=labels[arm])
 a.set(xlabel='Test year',ylabel='Brier score',title='(a) Controlled model and probability-map updates');a.set_xticks([2019,2020,2021]);a.legend(ncol=2,frameon=False,loc='upper left',fontsize=8.5)
 for label,color,marker in [('frozen',ORANGE,'s'),('rolling',BLUE,'o')]:
  for ax,cls,col in [(b,'all','cluster_coverage'),(c,'0','record_coverage')]:
   g=cov[(cov.class_label==cls)&(cov.method=='pooled_cluster_max')&cov.analysis.str.startswith(label)].copy();g['year']=g.analysis.str[-4:].astype(int);g=g.sort_values('year')
   ax.plot(g.year,g[col],color=color,marker=marker,ms=4,label=label.title(),ls='--' if label=='frozen' else '-')
 for ax,title,ylabel in [(b,'(b) Whole-cluster coverage','Simultaneous cluster coverage'),(c,'(c) Minority record coverage','B2-or-better record coverage')]:
  ax.axhline(.9,color=GRAY,ls=':',lw=.8);ax.set(xlabel='Test year',ylabel=ylabel,title=title,ylim=(0,1));ax.set_xticks([2019,2020,2021]);ax.legend(frameon=False,loc='lower left' if ax is b else 'upper left');ax.grid(axis='y',alpha=.12)
 save(fig,'Figure_S6_temporal_reliability','Controlled temporal scores and class-specific coverage')
 (args.output_dir/'figure_manifest.json').write_text(json.dumps({'font_family':'Times New Roman','font_sha256':hashlib.sha256(Path(fontfile).read_bytes()).hexdigest(),'matplotlib_version':matplotlib.__version__,'figures':exported},indent=2),encoding='utf-8')

if __name__=='__main__':main()
