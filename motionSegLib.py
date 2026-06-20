import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as sig
import pdb


################
def calcUMB(result, target, r=10):  ## 세로가 시계열, 가로는 차원
    length = result.shape[0]
    tStart = np.where(target == 1)[0][0]
    tEnd = np.where(target == 1)[0][-1]

    if length>=tEnd+r:
        end = tEnd+r
    else :
        end = length

    umnPeriod = np.append(np.arange( 0, tStart-r), np.arange( end, length))
    umbPeriod = np.arange( tStart+r, tEnd-r)
    btnPeriod = np.append(np.arange( tStart-r, tStart+r), np.arange( tEnd-r, end))

    temp = (result != target)
    umn = temp[umnPeriod].sum()
    umb = temp[umbPeriod].sum()
    btn = temp[btnPeriod].sum()

##    plt.figure()
##    plt.subplot(211), plt.plot(target.T)
##    plt.subplot(212), plt.plot(result.T)
##    plt.subplot(212), plt.plot(umnPeriod, np.zeros(len(umnPeriod)), 'o')
##    plt.subplot(212), plt.plot(btnPeriod, np.ones(len(btnPeriod)), 'o')
##    plt.subplot(212), plt.plot(umbPeriod, np.ones(len(umbPeriod))*0.5, 'o')

    if umb != 0:
        temp = np.append([0],np.diff(result[umbPeriod]))
        umbCount = len(np.where(temp==-1)[0])
##        print(umbCount)
        umbS = np.where(temp==-1)[0]
        umbE = np.where(temp==1)[0]
        # print(umbS)
        # print(umbE)

 
        if umbE.shape[0] != 0 and umbS.shape[0] != 0:
            if umbE[0] > umbS[0]  and umbE[-1] > umbS[-1]:
                umbL=max(umbE-umbS)
        ##        print('a')
            elif umbE[0] < umbS[0]  and umbE[-1] < umbS[-1]:
                umbS = np.insert(umbS, 0, 0)
                umbE = np.insert(umbE, -1, len(umbPeriod))
                umbL=max(umbE-umbS)
        ##        print('b')
            elif umbE[0] < umbS[0]  and umbE[-1] > umbS[-1]:
                umbS = np.insert(umbS, 0, 0)
                umbL=max(umbE-umbS)
        ##        print('c')
            else:
                umbE = np.insert(umbE, len(umbE), len(umbPeriod))
                umbL=max(umbE-umbS)
        ##        print('d')
        ##    print(umbL)
        elif umbE.shape[0] == 0 and umbS.shape[0] != 0:
            umbL = len(umbPeriod)-umbS[0]

        elif umbE.shape[0] != 0 and umbS.shape[0] == 0:
            umbL = umbE[0]
        else:
            umbL = len(umbPeriod)
    else:
        umbCount = 0
        umbL = 0

    
    return umb/len(result), umn/len(result), btn/len(result), umbCount, umbL
################

################
def calcACC(result, target):  ## 세로가 시계열, 가로는 차원

    tP = ((result == target) & (result==1)).sum()
    tN = ((result == target) & (result==0)).sum()
    fP = ((result != target) & (result==1)).sum()
    fN = ((result != target) & (result==0)).sum()

    acc = (tP+tN) / (tP+tN+fP+fN)*100

    return 100-acc
################

################
def calcFFT(data, pad=500, __SR=100):  ##입력 행렬은 반드시 Nx1 형태여야 한다.
    if len(data.shape) == 2 and data.shape[1]!=1:
        print('입력 데이터의 shape을 확인하세요')
        return

    freqData = np.abs(np.fft.fft(data, pad))[:int(pad/2)]
    freqIndex = np.linspace(0,int(__SR/2), int(pad/2))

    return freqIndex, freqData
################

################
def lowPassF(data, __order, __cutOff, __SR=100):
    if len(data.shape) == 2 and data.shape[1]!=1:
        print('입력 데이터의 shape을 확인하세요')
        return
    tapsL = sig.firwin(__order, __cutOff/(__SR/2), pass_zero='lowpass')
    filtData = sig.lfilter(tapsL, 1, data)
    [a, gd] = sig.group_delay((tapsL,1))
    return filtData, gd[0]

def highPassF(data, __order, __cutOff, __SR=100):
    if len(data.shape) == 2 and data.shape[1]!=1:
        print('입력 데이터의 shape을 확인하세요')
        return
    tapsH = sig.firwin(__order, __cutOff/(__SR/2), pass_zero='highpass')
    filtData = sig.lfilter(tapsH, 1, data)
    [a, gd] = sig.group_delay((tapsH,1))

    return filtData, gd[0]
################

def preprocess(data):
    
    #bias removal
    if len(data.shape) > 1:
        temp = data[:10, :].mean(0)
    else:
        temp = data[:10].mean()
    biasRdata = data - temp

    #lowpass Filtering
    __order = 9
    __cutOffL = 15
    __SR = 100
    tapsL = sig.firwin(__order, __cutOffL/(__SR/2), pass_zero='lowpass')
    filtData = sig.lfilter(tapsL, 1, biasRdata, axis = 0)

    #group delay calculation
    [a, gd] = sig.group_delay((tapsL,1))

    return filtData, gd[0]+5

def Baron(data, threshold, tapLN, cutoffL, tapHN, cutoffH, __SR=100): # 세로가 시계열, 가로는 차원

    #highpass F
    hpf, gd1 = highPassF(data, tapHN, cutoffH, __SR=100)
    #rectification
    hpfA = np.abs(hpf)
    #lowpass F
    lpf, gd2 = lowPassF(hpfA, tapLN, cutoffL, __SR=100)
##    plt.plot(lpf);plt.show()

    mask = np.where(lpf > threshold, 1, 0)
    
    return mask, gd1+gd2

def Bang(data, wSize, W, H, th):
##    wSize, W, H, threshold

    data = np.append(data, np.zeros(wSize))
    D = np.ones(wSize)/wSize
    a, gd1 = sig.group_delay((D, 1))

    count = data.shape[0] - wSize
    result = np.zeros(count)
    for i in range(count):
        result[i] = np.std(data[i:i+wSize])

##    plt.figure()
##    plt.subplot(311), plt.plot(target)
##    plt.subplot(312), plt.plot(data)
##    plt.subplot(313), plt.plot(result)
##    plt.show()

##    print(result >= th  )
    temp = result >= th
    for ii in range(count):
        if temp[ii:ii+H].all() and temp[ii] == True :
            start = ii
            break
        if ii == count :
            print('no result')

    if start+W > count:
        end = count
    else:
        if start+W+H > count:
            end = count
        else:
            for ii in range(start+W,len(result),1):
                if not temp[ii:ii+H].any() and temp[ii] == False :
                    end = ii
                    print(end)
                    break
                if ii == count :
                    end == count

    gd2 = max(W, H)

    result2 = np.zeros(count)
    result2[start:end] = 1
    return result2, gd1+gd2

def timeDcomp(data, td):
    temp = np.zeros(len(data))
    temp[:-td] = data[td:]
    return temp
    

def paraCd(data):
        # create data
    num, dim = data.shape
    x=np.arange(dim+1)
##    y1=[2,15,1,5,0]
##    y2=[3,12,3,5,0]
    ylim1 = [0, 0, 0, 0, 0]
    ylim2 = [20, 20, 20, 20, 20]
    
    # make subplots
    fig, (ax1,ax2,ax3,ax4) = plt.subplots(1, 4, sharey=False)
    ax = (ax1,ax2,ax3,ax4)
     
    # plot subplots and set xlimit
    for i in range(4):
        for j in range(num):
            ax[i].plot(x,np.append(data[j,:],0))
        ax[i].set_ylim([ ylim1[i],ylim2[i]])
        ax[i].set_xlim([ x[i],x[i+1]])
        if i == 0:
            ax[i].set_xlabel('100-acc')
        elif i == 1:
            ax[i].set_xlabel('UMBR')
        elif i == 2:
            ax[i].set_xlabel('UMBL')
        else:
            ax[i].set_xlabel('TimeD')
    # set width space to zero
    plt.subplots_adjust(wspace=0)

    plt.legend(('Baron','Benbasat','Choi'))


    # show plot
    plt.show()

def Benbasat(data, threshold, windowSize):
    # piecewise standard deviation
    # data : input shape - axis 1
    addSize = int(windowSize/2)

    dataA = np.append(np.append(np.zeros(addSize), data), np.zeros(addSize))

    D = np.ones(windowSize)/windowSize
##    print(D)
    w, gd = sig.group_delay((D, 1))
##    print(gd[0])

    count = np.arange(addSize,data.shape[0]+addSize)
    result = np.zeros(data.shape[0]) #104
    for i in count:
        result[i-addSize] = np.std(dataA[i-addSize:i+addSize])
    mask = np.where(result >= threshold, 1, 0)

##    plt.figure()
##    plt.subplot(3,1,1)
##    plt.plot(data[:-windowSize])
##
##    plt.subplot(3,1,2)
##    plt.plot(result)
##
##    plt.subplot(3,1,3)
##    plt.plot(mask)
##    plt.show()

    return mask, gd[0]


def Choi(data, threshold, windowSize):
    # postech
    # data : input shape - axis 3
    addSize = int(windowSize/2)

    dataA  = np.vstack((np.zeros((windowSize, data.shape[1])), data, np.zeros((windowSize, data.shape[1]))))
    D = np.ones(windowSize)/windowSize
    w, gd = sig.group_delay((D,1))

    count = np.arange(addSize,data.shape[0]+addSize)
    result = np.zeros_like(data)
    for i in count:
        result[i-addSize, :] = np.std(dataA[i-addSize:i+addSize,:],0)
    
    result = np.max(result, axis=1)
    mask = np.where(result >= threshold, 1, 0)

##    plt.figure()
##    plt.subplot(3,1,1)
##    plt.plot(data)
##
##    plt.subplot(3,1,2)
##    plt.plot(result)
##
##    plt.subplot(3,1,3)
##    plt.plot(mask)
##    plt.show()

    return mask, gd[0]
