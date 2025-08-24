import numpy as np

# vector addition

v = np.array([1,2,3])
y = np.array([4,5,6])

print(f"the sum of vect v any y is:", y+v)

#vector dot operator

x = np.dot(y,y)

print(f"the multiple of vector v and y is:", x)

#multiplying matrices

m1 = np.array([[1,2],[3,4]])
m2 = np.array([[5,6],[7,8]])

mm = np.dot(m1,m2)

print(f"the multiplication of the 2d matrix is: \n",mm)

##--------------------------FOR SUBSTRACTION IT"S THE SAME AS ADDITION


m1 = np.array([[1, 2], [3, 4]])
m2 = np.array([[5, 6], [7, 8]])
if m1.shape == m2.shape:
    md = m1 / m2
    print(f"The element-wise division of the matrices is:\n{md}")
else:
    print("Element-wise division not possible due to mismatched dimensions.")

# Matrix division using inverse (for square, non-singular matrices)
if m1.shape[0] == m1.shape[1] and np.linalg.det(m1) != 0:
    mdi = np.dot(np.linalg.inv(m1), m2)  # Using inverse
    print(f"The division of matrices using inverse is:\n{mdi}")
    
    mdi_solve = np.linalg.solve(m1, m2)  # Using solve
    print(f"The division of matrices using solve is:\n{mdi_solve}")
else:
    print("Matrix division using inverse/solve is not possible (non-square or singular matrix).")

# Pseudo-inverse for non-square or singular matrices
mdi_pinv = np.dot(np.linalg.pinv(m1), m2)  # Pseudo-inverse handles all cases
print(f"The division of matrices using pseudo-inverse is:\n{mdi_pinv}")
