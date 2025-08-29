import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
# a=np.array([[1,2,3,4,5],[12,2,4,6,7]])
# print(a)
# print(a.flatten())
# print(a>1)
#图像部分
# x=np.arange(0,2*np.pi,0.1)
# y=np.sin(x)
# y1=np.cos(x)
# plt.plot(x,y,label='sin')
# plt.plot(x,y1,linestyle='--',label='cos')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('sin and cos')
# plt.legend()
# plt.show()
#####图像
# img=imread(r"C:\Users\SaberShuo\Desktop\LuFei.jpg")
# plt.imshow(img)
# plt.show()
####感知机
# def AND(x1,x2):
#     w1,w2,theta=0.5,0.5,1
#     tem=w1*x1+w2*x2
#     if tem<theta:
#         return 0
#     elif tem>=theta:
#         return 1
# print(AND(0,0))
# print(AND(1,0))
# print(AND(0,1))
# print(AND(1,1))
######权重和偏置
# x=np.array([0,1])
# w=np.array([0.5,0.5])
# b=-0.7
# print(np.sum(w*x)+b)
##
# def sigmoid(x):
#     return 1/(1+np.exp(-x))
# x=np.arange(-5.0,5.0,0.1)
# print(np.ndim(x))
# print(x.shape)
a=np.array([[1,2],[3,4]])
b=np.array([[5,6],[7,8]])
c=np.dot(a,b)
print(c)
