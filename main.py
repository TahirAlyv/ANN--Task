import numpy as np
from sklearn.neural_network import MLPClassifier


pos1 = [1, 1, 0,
        -1, -1, 0,
         0,  0, 0]


pos2 = [1, 0, 0,
        -1, -1, 1,
         0,  0, 0]


pos3 = [1, 0, 0,
         0, 0, -1,
        -1, 1, 0]


pos4 = [0, -1, 0,
        0,  1, 0,
        0,  0, 0]


pos5 = [1, -1, 1,
         0,  1, -1,
         0,  0, 0]

X = np.array([pos1, pos2, pos3, pos4, pos5])


y = np.array([2,6,4,0,6 ])

model = MLPClassifier(
    hidden_layer_sizes=(20,),
    activation='relu',
    max_iter=800
)

model.fit(X, y)



test_board = np.array(pos2).reshape(1, -1)
pred = model.predict(test_board)
print("Predicted move:", pred)

test_board2 = np.array(pos5).reshape(1, -1)
pred = model.predict(test_board2)
print("Predicted move:", pred)
