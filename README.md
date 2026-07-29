# ictai26gcrul

#To Run LR, RF, RIPPER, and SVM

python3 cross_LR_RF_RIPPER_SVM.py data.csv

> it compute the accuracy for the corresponding solver and generate two dataset : data_train.csv and data_test.csv for GCRUL appraoch

#To Run GCRUL, go to core and compile after

./gcrul -k=value data_train.csv 

# register the found pattern in pattern.txt.

# to compute the accuracy on the test data of gcrul :

python3 gcrul_test_acc.py data.test.csv pattern.txt




