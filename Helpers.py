from typing import List
import math
import torch

def BinaryToPick3(binary):
    number = 0
    for i in range(0, len(binary)):
        number += round(float(binary[i])) * pow(2, i)
    
    return [
		number % 10,
		math.floor((number % 100)/10),
		math.floor((number % 1000)/100)
    ]

def Pick3ToBinary(pick: List[int]):
	bin = []

	number = 0

	for i in range(0, len(pick)):
		number += pick[i] * pow(10, i)

	return Pick3ToBinary(pick)


def Pick3ToBinary(pick: int):
	bin = []

	while (pick > 0):
		bin.insert(0, pick % 2)
		pick = math.floor(pick / 2)

	while len(bin) < 10:
		bin.insert(0,0)

	return bin


def CombineLists(lists: List[List[any]]):
    outlist = []
    for lst in lists:
        for item in lst:
            outlist.append(item)
    return outlist


def GetReturn(prediction: List[int], actual: List[int]):
    value = -1

    if (prediction[0] == actual[0] and prediction[1] == actual[1] and prediction[2] == actual[2]):
        value += 350
    
    for predNum in prediction:
        for actNum in actual:
            if (actNum == predNum):
                actual.remove(actNum)
                break
    
    if (len(actual) == 0):
        if (prediction[0] == prediction[1] or prediction[1] == prediction[2]):
            value += 50
        else:
            value += 126

    return value

    