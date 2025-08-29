import numpy as np
a=np.array([0,0,1,0,0,0,0])
b=np.array([0.1,0.05,0.6,0,0.05,0.1,0])
delat=1e-7
loss=-np.sum(a*np.log(b+delat))
print(loss)











