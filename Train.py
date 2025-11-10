from Net import Net

import random
import os

from torch import nn
import torch
import traceback

from Helpers import *

device = "cpu"
samples = 1
# torch.manual_seed(999)

Tensor = torch.cuda.FloatTensor if device=="cuda" else torch.FloatTensor

torch.autograd.set_detect_anomaly(True)

def saveNet(net):
    torch.save(net, "./NetData.net")
    print("\nNet Saved")


if (os.path.exists("./NetData.net")):
    print ("Loading Net")
    net = torch.load(f"./NetData.net")
else:
    net =  Net(10,10)

if device=="cuda":
    net.cuda()
    
optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.8, dampening=0, weight_decay=0.001, nesterov=True)
# optimizer = torch.optim.Adagrad(net.parameters(), 0.05, 0.001, 0.001, 0.01, 0.1)

lossFn = nn.MSELoss()

data = [
    # [[0,0,0,0], [0,0,0,1]],
    # [[0,0,0,1], [0,0,1,0]],
    # [[0,0,1,0], [0,0,1,1]],
    # [[0,0,1,1], [0,1,0,0]],
    # [[0,1,0,0], [0,1,0,1]],
    # [[0,1,0,1], [0,1,1,0]],
    # [[0,1,1,0], [0,1,1,1]],
    # [[0,1,1,1], [1,0,0,0]],
    # [[1,0,0,0], [1,0,0,1]],
    # [[1,0,0,1], [1,0,1,0]],
    # [[1,0,1,0], [1,0,1,1]],
    # [[1,0,1,1], [1,1,0,0]],
    # [[1,1,0,0], [1,1,0,1]],
    # [[1,1,0,1], [1,1,1,0]],
    # [[1,1,1,0], [1,1,1,1]],
    # [[1,1,1,1], [0,0,0,0]]
]

f = open("HistoricData.csv", "r")
stringData = f.readlines()
f.close()


oneAgo = []
twoAgo = []
threeAgo = []
for line in stringData:
    current = Pick3ToBinary(int(line))
    if (len(oneAgo) > 0):
        data.append([
            oneAgo,
            # CombineLists([threeAgo,twoAgo,threeAgo]),
            current
        ])
    
    threeAgo = twoAgo
    twoAgo = oneAgo
    oneAgo = current

trainData = data[0:-100]
testData = data[-100:-1]


lossTotal = 0
lossCount = 0

try:
    for epoch in range(500):
        if (epoch % 50 == 0 and epoch > 0):
            saveNet(net)

        
        currentLoss = 0
        lossTotal = 0
        
        
        for datum in data[epoch:len(data) - 500 + epoch]:
            net.zero_grad()
            inData = datum[0]
            outData = datum[1]

            predict = net(Tensor(inData))

            loss = lossFn(Tensor(predict), Tensor(outData))

            # if (predict[0] == 1):
            #     loss *= 0.1
            # if (predict[1] == 1):
            #     loss *= 0.1
            # if (predict[2] == 1):
            #     loss *= 0.1
            # if (predict[3] == 1):
            #     loss *= 0.1

            # loss = tf.where()

            # loss = torch.where(
            #     abs(predict[0] - outData[0]) < 0.1 and abs(predict[1] - outData[1]) < 0.1 and abs(predict[2] - outData[2]) < 0.1 and abs(predict[3] - outData[3]) < 0.1,
            #         -1.0,
            #         torch.where(
            #             abs(predict[0] - outData[0]) < 0.2 and abs(predict[1] - outData[1]) < 0.2 and abs(predict[2] - outData[2]) < 0.2 and abs(predict[3] - outData[3]) < 0.2,
            #             0.0,
            #             torch.where(
            #                 abs(predict[0] - outData[0]) < 0.3 and abs(predict[1] - outData[1]) < 0.3 and abs(predict[2] - outData[2]) < 0.3 and abs(predict[3] - outData[3]) < 0.3,
            #                 1.0,
            #                 torch.where(
            #                     abs(predict[0] - outData[0]) < 0.4 and abs(predict[1] - outData[1]) < 0.4 and abs(predict[2] - outData[2]) < 0.4 and abs(predict[3] - outData[3]) < 0.4,
            #                     2.0,
            #                     torch.where(
            #                         abs(predict[0] - outData[0]) < 0.5 and abs(predict[1] - outData[1]) < 0.5 and abs(predict[2] - outData[2]) < 0.5 and abs(predict[3] - outData[3]) < 0.5,
            #                         3.0,
            #                         4.0
            #                     )
            #                 )
            #             )
            #         )
            #     )

            # loss.requires_grad = True
            loss.backward()
            

            lossTotal += loss

        optimizer.step()
        print(f'{epoch}  - Loss:{lossTotal:07.5f}',end='\r')

except KeyboardInterrupt:
    total = 0
    for datum in testData:
        predict = net(Tensor(datum[0]))
        predictPick = BinaryToPick3(predict)
        actualPick = BinaryToPick3(datum[1])

        returnAmt = GetReturn(predictPick, actualPick)
        total += returnAmt

        print(f"actualPick: {''.join(map(str,actualPick))}    predictPick:{''.join(map(str,predictPick))}         value: {returnAmt}     ")


    print(f"Return over {len(testData)} tries: {total}")

    print("Keyboard Interrupt: Saving Net")
    saveNet(net)
except:
    traceback.print_exc()
    saveNet(net)