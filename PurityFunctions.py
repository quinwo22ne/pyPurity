

import math 
import numpy as np

def funcJustExp(x,Q,fallTime):
    return Q*np.exp((-x)/fallTime)

def funcPreamp2(x, baseline, Q, t0,deltat1,riseTime):
    lifeTime=1e8
    tauEff=1./((1./riseTime - 1./lifeTime))
    t1=t0+deltat1
    def funcNext(x):
        #print("Here: "+str(t1))
        #secondPart= Q*tauEff*(np.exp((t1-x)/riseTime)*math.exp((t0-t1)/lifeTime)-np.exp((t0-x)/riseTime)))
        return np.where(x<t1,Q*tauEff*np.exp((t0-x)/lifeTime)*(1-np.exp((t0-x)/tauEff)),Q*tauEff*(np.exp((t1-x)/riseTime)*math.exp((t0-t1)/lifeTime)-np.exp((t0-x)/riseTime)))
    return np.where(x<t0,baseline,baseline+funcNext(x))

#Define a function which will operate on an array of x values all at once
#This function is zero until some offset and then exponential falls with a given time constant
def response2(x,offset,tau,tauRise,norm):
    return norm*(1/(1+np.exp(-(x-offset)/tauRise)))*np.exp(-(x-offset)/tau)  

#Define a function which will operate on an array of x values all at once
#This function is zero until some offset and then exponential falls with a given time constant
def response(x,offset,tau,norm):
    conds = [x<0,(x>=0) & (x < offset), x>=offset]   #The two regions of x
    funcs = [lambda x: 0, lambda x:0, lambda x: norm*np.exp(-x/tau)]  #the lambda keyword is allowing us to define a quick function
    return np.piecewise(x, conds, funcs)  #Now do the piecewise calculation and return it



def funcCathodeMinusAnodeNoTau(x,koff,krise,kQ,aoff,arise,aQ):
    tauk=3.1e5
    taua=1.8e5
    return response2(x,koff,tauk,krise,kQ)-response2(x,aoff,taua,arise,aQ)

def greenFunction(x,F_elec,t0,Q0,dt):
    """ Model the preamp output using a Green's function approach.
    
    This code was adapted from the the calulateLifetime ROOT code which was
    used in during the first run of ProtoDUNE

    Keyword arguments:
    F_elec -- The time constant of the electronics
    T_life -- The lifetime
    t0 -- The time of the start of the rise
    Q0 -- The charge in the pulse
    dt -- The length of th rise ( t1=t0+dt == start of the fall)
    """
    return greenFunctionFreeBaseline(x,F_elec,t0,Q0,dt,0)



def greenFunctionFreeBaseline(x,F_elec,t0,Q0,dt,baseline):
    """ Model the preamp output using a Green's function approach.
    
    This code was adapted from the the calulateLifetime ROOT code which was
    used in during the first run of ProtoDUNE

    Keyword arguments:
    F_elec -- The time constant of the electronics
    T_life -- The lifetime
    t0 -- The time of the start of the rise
    Q0 -- The charge in the pulse
    dt -- The length of th rise ( t1=t0+dt == start of the fall)
    """
    T_life=5e6 #RJN temporary change
    t1=t0+dt
#    baseline=0  #RJN change
    y=np.ones(x.shape)
    y=y*baseline  #Start with the baseline
    #if(x[0]<t0) return baseline;
    start=1./((dt)*((1./T_life)-(1./F_elec)))
    fallExp=np.exp(-1*(x-t0)/F_elec)
    riseExp=np.exp(-1*(x-t0)/T_life)
    bigExp=fallExp*(1 - np.exp(-1*(dt)*(1./T_life - 1./F_elec)));

    #Now need to add return something in the range x>t0 and x<t1, but something
    #else for x>t1
    mid=np.ones(x.shape)
    mid[x<t0]=0
    mid[x>t1]=0
    mid=mid*Q0*start*(fallExp-riseExp)
    high=np.zeros(x.shape)
    high[x>=t1]=(Q0*start*bigExp)[x>=t1]

    return y+mid+high

def getCorrectedVals(channel,vals):
    correctionFactors=[1,1.  , 0.74,1., 1.  , 0.88]
    return vals*correctionFactors[channel]


def greenFunctionFixedTauElectronic(channel):
    #These numbers taken from fits to the data during the preamplifier calibration of December 2024
    tauElec=[3e5,327000.0, 150000.0,3e5,350000.0,288000.0]
    #tauElec=[3e5,327000.0, 195000.0,3e5,250000.0,288000.0]
    F_elec=tauElec[channel]
    def greenFunctionHidden(x,t0,Q0,dt):
        """ Model the preamp output using a Green's function approach.
        
        This code was adapted from the the calulateLifetime ROOT code which was
        used in during the first run of ProtoDUNE
    
        Keyword arguments:
        F_elec -- The time constant of the electronics
        T_life -- The lifetime
        t0 -- The time of the start of the rise
        Q0 -- The charge in the pulse
        dt -- The length of th rise ( t1=t0+dt == start of the fall)
        """
        T_life=1e6 #RJN temporary change
        t1=t0+dt
        baseline=0  #RJN change
        y=np.ones(x.shape)
        y=y*baseline  #Start with the baseline
        #if(x[0]<t0) return baseline;
        start=1./((dt)*((1./T_life)-(1./F_elec)))
        fallExp=np.exp(-1*(x-t0)/F_elec)
        riseExp=np.exp(-1*(x-t0)/T_life)
        bigExp=fallExp*(1 - np.exp(-1*(dt)*(1./T_life - 1./F_elec)));
    
        #Now need to add return something in the range x>t0 and x<t1, but something
        #else for x>t1
        mid=np.ones(x.shape)
        mid[x<t0]=0
        mid[x>t1]=0
        mid=mid*Q0*start*(fallExp-riseExp)
        high=np.zeros(x.shape)
        high[x>=t1]=(Q0*start*bigExp)[x>=t1]
    
        return y+mid+high
    return greenFunctionHidden


def funcCathodeMinusAnode(x,ktauelec,kt0,kQ0,kdt,atauelec,at0,aQ0,adt):
    return greenFunction(x,ktauelec,kt0,kQ0,kdt)-greenFunction(x,atauelec,at0,aQ0,adt)




def estimateT0Q0(x,y,isAnode=True):
    sign=+1
    if not isAnode:
        sign=-1
        Q0=sign*np.max(np.abs(y))
        T0=x[np.argmax(np.abs(y))]
    else:
        sign=+1
        afterNoise=int(0.1*len(x))
        Q0=np.max(y[afterNoise:])
        T0=x[afterNoise:][np.argmax(y[afterNoise:])]
    return T0,Q0

def estimateLifetime(QA,QK,t1,t2,t3):
    """ Simple function to estimate lifetime from cathode and anode signals
    
    This code is taken from Eqn. 4.19 of arXiv:2005.08187v3 [physics.ins-det] 17 Sep 2020

    Keyword arguments:
    QA -- The charge on the anode
    QK -- The charge on the cathode
    t1 -- The rise time of the cathode signal
    t2 -- The drift time
    t3 -- The rise time of anode signal
    """
    return -1*(t2 +0.5*(t1+t3))/np.log(QA/QK) 
    

    