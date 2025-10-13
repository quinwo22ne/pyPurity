import uproot
import matplotlib.pyplot as plt
import numpy as np

import sys
import argparse

## This bit just handles the arguments
parser = argparse.ArgumentParser(
                    prog='getLifetime',
                    description='Extracts information from the cathode and anode signals',
                    epilog='It almost certainly will not work at first')

parser.add_argument('dirname')           # positional argument
parser.add_argument('run')           # positional argument
parser.add_argument('offrun')           # positional argument
parser.add_argument('-t', '--transparency')
parser.add_argument('-p', '--plots',action='store_true')  # on/off flag
parser.add_argument('-f', '--showfits',action='store_true')  # on/off flag
args = parser.parse_args()
print(args.dirname, args.run, args.offrun,args.plots,args.transparency)

rundir=f"Run{int(args.run):03d}"
offdir=f"Run{int(args.offrun):03d}"

doPlots=args.plots
showFits=args.showfits

filename=args.dirname+"/"+rundir+'/RawAverages_ch0.root'
print("Will be looking at",filename)

file0=uproot.open(filename)
print(file0.keys())

titleList=["Cathode PrM-1","Anode PrM-1","Cathode PrM-2","Anode PrM-2"]
titleList=['Channel 1','Channel 2','Channel 4','Channel 5']
nameList=['k1','a1','k2','a2']
chList=[1,2,4,5]
grList=[]
offList=[]
for i in range(len(chList)): 
    filename=args.dirname+"/"+rundir+'/RawAverages_ch'+str(chList[i])+'.root'
    file=uproot.open(filename)
    grList.append(file['avg100/gavg100_0'])
    
    filename=args.dirname+"/"+offdir+'/RawAverages_ch'+str(chList[i])+'.root'
    file=uproot.open(filename)
    offList.append(file['avg100/gavg100_0'])


plotDir=args.dirname+"/"+rundir+"/plots"

single_results=args.dirname+"/"+rundir+"/single_fit_results.csv"
double_results=args.dirname+"/"+rundir+"/double_fit_results.csv"

import os
if doPlots:
    try:
        os.mkdir(plotDir)
    except OSError as error:
        print(error)    



from PurityFunctions import estimateT0Q0,greenFunctionFixedTauElectronic,getCorrectedVals,estimateLifetime,greenFunction
from scipy.optimize import curve_fit
from scipy.signal import butter,filtfilt


strform="{x:.2f}"
def to2dp(val):
    return strform.format(x=val)
    
timeList=grList[2].values('x')
rawPopts=[]
p0=[ 0.1e6,-200,0.8e4]

isAnode=[False,True,False,True]

order=3
normal_cutoff=0.001

# Get the filter coefficients 
filterb, filtera = butter(order, normal_cutoff, btype='low', analog=False)

def doSubtractAndFilter(vals,offvals,doFilter=True):
    newoff=np.array(offvals)
    newoff[timeList>40000]=0
    newvals=(vals-offvals)
    newvals=newvals-np.mean(newvals[timeList<10000])
    if doFilter:
        return filtfilt(filterb, filtera, newvals)
    return newvals    


for i in range(len(chList)):
    print("Channel",chList[i])
    vals=doSubtractAndFilter(grList[i].values('y'),offList[i].values('y'),True)
    vals=getCorrectedVals(chList[i],vals)
    T0,Q0=estimateT0Q0(timeList,vals,isAnode[i])
    print("T0,Q0",T0,Q0)
    p0[0]=T0
    p0[1]=Q0
    print("p0 for chan ",i,p0)
    thisFunc=greenFunctionFixedTauElectronic(chList[i])

    popt,pcov = curve_fit(thisFunc,timeList[::10],vals[::10],p0=p0)

    print(popt)
    rawPopts.append(popt)
    fitCurve=thisFunc(timeList,*popt)

    if doPlots:
        print("Making plots")
        fig,ax=plt.subplots()
        ax.plot(timeList,vals,label='Average')
        names=["t","q","dt"]
        label=""
        scale=[1e-6,1,1e-6]
        
        for ij in range(len(popt)):
            if ij>0:
                label=label+", "
            label=label+names[ij]+"="+to2dp(popt[ij]*scale[ij])
        
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Scaled Voltage (mV)")
        ax.set_title(rundir+" - "+titleList[i])
        ax.legend()
        fig.savefig(plotDir+"/channel"+str(chList[i])+".png")
        if showFits:
            ax.plot(timeList,fitCurve,label=label,color='red',linestyle='dashed')
            ax.legend()
            fig.savefig(plotDir+"/channelFit"+str(chList[i])+".png")


#PrM-1
QK1=rawPopts[0][1]
TK1=rawPopts[0][0]
DTK1=rawPopts[0][2]

QA1=rawPopts[1][1]
TA1=rawPopts[1][0]
DTA1=rawPopts[1][2]


#PrM-2
QK2=rawPopts[2][1]
TK2=rawPopts[2][0]
DTK2=rawPopts[2][2]

QA2=rawPopts[3][1]
TA2=rawPopts[3][0]
DTA2=rawPopts[3][2]

strform="{x:.2f}"
def to2dp(val):
    return strform.format(x=val)

print("QK1",to2dp(QK1))
print("QA1",to2dp(QA1))
print("TK1",to2dp(TK1))
print("TA1",to2dp(TA1))
print("DTK1",to2dp(DTK1))
print("DTA1",to2dp(DTA1))

R=1
if args.transparency is not None:
    R=float(args.transparency)

print("Assuming grid transparency of",R)

lifetime1=estimateLifetime(QA1/R,np.abs(QK1),DTK1,TA1-(TK1+DTK1),DTA1)
print("PrM-1 Lifetime",to2dp(lifetime1/1e6),"ms")

print("\n")

print("QK2",to2dp(QK2))
print("QA2",to2dp(QA2))
print("TK2",to2dp(TK2))
print("TA2",to2dp(TA2))
print("DTK2",to2dp(DTK2))
print("DTA2",to2dp(DTA2))


lifetime2=estimateLifetime(QA2/R,np.abs(QK2),DTK2,TA2-(TK2+DTK2),DTA2)
print("PrM-2 Lifetime",to2dp(lifetime2/1e6),"ms")


kch=4
ach=5


def funcCathodeMinusAnodeTauFixed(t,kt0,kQ0,kdt,at0,aQ0,adt):
    return greenFunctionFixedTauElectronic(kch)(t,kt0,kQ0,kdt)-greenFunctionFixedTauElectronic(ach)(t,at0,aQ0,adt)

def funcCathodeMinusAnode(t,ktau,kt0,kQ0,kdt,atau,at0,aQ0,adt):
    return greenFunction(t,ktau,kt0,kQ0,kdt)-greenFunction(t,atau,at0,aQ0,adt)


    

kch=1
ach=2
timeList=grList[0].values('x')
cathode=getCorrectedVals(1,doSubtractAndFilter(grList[0].values('y'),offList[0].values('y'),True))
anode=getCorrectedVals(2,doSubtractAndFilter(grList[1].values('y'),offList[1].values('y'),True))
diff2=cathode-anode
p0=[TK1,QK1,DTK1,TA1,QA1,DTA1]
if QK1>0:
    #Failed to fit the cathode
    p0[1]=np.min(cathode)
    p0[0]=6e4
print("p0",p0)
popt1a,pcov1a=curve_fit(funcCathodeMinusAnodeTauFixed,timeList[::1000],diff2[::1000],p0=p0)
print("popt1a",popt1a)


p0=[3e5,TK1,QK1,DTK1,3e5,TA1,QA1,DTA1]
if QK1>0:
    #Failed to fit the cathode
    p0[2]=np.min(cathode)
    p0[1]=6e4
popt1b,pcov=curve_fit(funcCathodeMinusAnode,timeList[::1000],diff2[::1000],p0=p0)

if doPlots:
    
    fig,ax=plt.subplots()
    ax.plot(timeList,cathode,label="Cathode")
    ax.plot(timeList,anode,label="Anode")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Cathode-Anode Voltage (mV)")
    ax.set_title(rundir+" Cathode - Anode PrM-1")
    ax.legend()
    fig.savefig(plotDir+"/cathodeAnodePrm1.png")
    
    
    fig,ax=plt.subplots()
    ax.plot(timeList,diff2,label="Cathode-Anode")
    names=["tk","qk","dtk","ta","qa","dta"]
    label1a=""
    scale=[1e-6,1,1e-6,1e-6,1,1e-6]
    for i in range(len(popt1a)):
        if i>0:
            label1a=label1a+", "
        label1a=label1a+names[i]+"="+to2dp(popt1a[i]*scale[i])

    names=["tauk","tk","qk","dtk","taua","ta","qa","dta"]
    label1b=""
    scale=[1e-6,1e-6,1,1e-6,1e-6,1e-6,1,1e-6]
    for i in range(len(popt1b)):
        if i>0:
            label1b=label1b+", "
        label1b=label1b+names[i]+"="+to2dp(popt1b[i]*scale[i])
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Cathode-Anode Voltage (mV)")
    ax.set_title(rundir+" Cathode - Anode PrM-1")
    ax.legend()
    fig.savefig(plotDir+"/cathodeMinusAnodePrm1.png")
    if showFits:
        ax.plot(timeList[::1000],funcCathodeMinusAnodeTauFixed(timeList[::1000],*popt1a),label=label1a)
        ax.plot(timeList[::1000],funcCathodeMinusAnode(timeList[::1000],*popt1b),label=label1b)
        ax.legend()
        fig.savefig(plotDir+"/cathodeMinusAnodePrm1Fit.png")


kch=4
ach=5
timeList=grList[2].values('x')
cathode=getCorrectedVals(4,doSubtractAndFilter(grList[2].values('y'),offList[2].values('y'),True))
anode=getCorrectedVals(5,doSubtractAndFilter(grList[3].values('y'),offList[3].values('y'),True))
diff2=cathode-anode
p0=[TK2,QK2,DTK2,TA2,QA2,DTA2]
popt2a,pcov=curve_fit(funcCathodeMinusAnodeTauFixed,timeList[::1000],diff2[::1000],p0=p0)
#print(popt2a)
p0=[3e5,TK2,QK2,DTK2,3e5,TA2,QA2,DTA2]
popt2b,pcov=curve_fit(funcCathodeMinusAnode,timeList[::1000],diff2[::1000],p0=p0)
#print(popt2b)
if doPlots:
    
    fig,ax=plt.subplots()
    ax.plot(timeList,cathode,label="Cathode")
    ax.plot(timeList,anode,label="Anode")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Cathode-Anode Voltage (mV)")
    ax.set_title(rundir+" Cathode - Anode PrM-2")
    ax.legend()
    fig.savefig(plotDir+"/cathodeAnodePrm2.png")
    
    fig,ax=plt.subplots()
    ax.plot(timeList,diff2,label="Cathode-Anode")
    names=["tk","qk","dtk","ta","qa","dta"]
    label2a=""
    scale=[1e-6,1,1e-6,1e-6,1,1e-6]
    for i in range(len(popt2a)):
        if i>0:
            label2a=label2a+", "
        label2a=label2a+names[i]+"="+to2dp(popt2a[i]*scale[i])
    
    
    names=["tauk","tk","qk","dtk","taua","ta","qa","dta"]
    label2b=""
    scale=[1e-6,1e-6,1,1e-6,1e-6,1e-6,1,1e-6]
    for i in range(len(popt2b)):
        if i>0:
            label2b=label2b+", "
        label2b=label2b+names[i]+"="+to2dp(popt2b[i]*scale[i])
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Cathode-Anode Voltage (mV)")
    ax.set_title(rundir+" Cathode - Anode PrM-2")
    ax.legend()
    fig.savefig(plotDir+"/cathodeMinusAnodePrm2.png")
    if showFits:
        ax.plot(timeList[::1000],funcCathodeMinusAnodeTauFixed(timeList[::1000],*popt2a),label=label2a)
        ax.plot(timeList[::1000],funcCathodeMinusAnode(timeList[::1000],*popt2b),label=label2b)
        ax.legend()
        fig.savefig(plotDir+"/cathodeMinusAnodePrm2Fit.png")


varTitles="Run, Offrun, R, QK1 (mV), QA1 (mV), TK1 (ms), TA1(ms), DTK1(ms), DTA1(ms), Life1(ms), QK2 (mV), QA2 (mV), TK2(ms), TA2(ms), DTK2(ms), DTA2(ms), Life2\n"
varList=[args.run,args.offrun,R,QK1,QA1,TK1/1e6,TA1/1e6,DTK1/1e6,DTA1/1e6,lifetime1/1e6,QK2,QA2,TK2/1e6,TA2/1e6,DTK2/1e6,DTA2/1e6,lifetime2/1e6]

with open(single_results, "w") as csv_file:
    csv_file.write(varTitles)
    count = 0
    varStr=""
    for var in varList:
        if type(var) is np.float64:
            varStr=varStr+str(var)
        else:
            varStr=varStr+str(var)
        varStr=varStr+", "
        count=count+1    
    csv_file.write(varStr)

life1a=estimateLifetime(popt1a[4]/R,np.abs(popt1a[1]),popt1a[2],popt1a[3]-(popt1a[0]+popt1a[2]),popt1a[5])
life2a=estimateLifetime(popt2a[4]/R,np.abs(popt2a[1]),popt2a[2],popt2a[3]-(popt2a[0]+popt2a[2]),popt2a[5])
life1b=estimateLifetime(popt1b[6]/R,np.abs(popt1b[2]),popt1b[3],popt1b[5]-(popt1b[1]+popt1b[3]),popt1b[7])
life2b=estimateLifetime(popt2b[6]/R,np.abs(popt2b[2]),popt2b[3],popt2b[5]-(popt2b[1]+popt2b[3]),popt2b[7])
#names=["tauk","tk","qk","dtk","taua","ta","qa","dta"]

#names=["tk","qk","dtk","ta","qa","dta"]

doubleVarList=[args.run,args.offrun,R,popt1a[0]/1e6,popt1a[1],popt1a[2]/1e6,popt1a[3]/1e6,popt1a[4],popt1a[5]/1e6,life1a/1e6,popt2a[0]/1e6,popt2a[1],popt2a[2]/1e6,popt2a[3]/1e6,popt2a[4],popt2a[5]/1e6,life2a/1e6]


doubleVarList=doubleVarList+[popt1b[0]/1e6,popt1b[1]/1e6,popt1b[2],popt1b[3]/1e6,popt1b[4]/1e6,popt1b[5]/1e6,popt1b[6],popt1b[7]/1e6,life1b/1e6,popt2b[0]/1e6,popt2b[1]/1e6,popt2b[2],popt2b[3]/1e6,popt2b[4]/1e6,popt2b[5]/1e6,popt2b[6],popt2b[7]/1e6,life2b/1e6]

doubleVarTitles="Run,Offrun,R,TK1(ms),QK1(mV),DTK1(ms),TA1(ms),QA1(mV),DTA1(ms),Life1(ms),TK2(ms),QK2(mV),DTK2(ms),TA2(ms),QA2(mV),DTA2(ms),Life2(ms),TauK1(ms),TK1(ms),QK1(mV),DTK1(ms),TauA1(ms),TA1(ms),QA1(mV),DTA1(ms),Life1(ms),TauK2(ms),TK2(ms),QK2(mV),DTK2(ms),TauA2(ms),TA2(ms),QA2(mV),DTA2(ms),Life2(ms)\n"


with open(double_results, "w") as csv_file:
    csv_file.write(doubleVarTitles)
    count = 0
    varStr=""
    for var in doubleVarList:
        if type(var) is np.float64:
            varStr=varStr+str(var)
        else:
            varStr=varStr+str(var)
        varStr=varStr+", "
        count=count+1    
    csv_file.write(varStr)




