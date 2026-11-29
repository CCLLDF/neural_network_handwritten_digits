import scipy.stats as stats
import numpy as np
import scipy.special as sp
import csv

class Neural_network:
    def __init__(self, learning_rate,hiddennodes,outputnodes,inputnodes):
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        self.lr = learning_rate

        self.activation_function = lambda x: sp.expit(x)

        self.wih =  stats.norm(loc = 0,scale = self.hnodes**-0.5).rvs(random_state = 1 ,size = (self.hnodes,self.inodes))
        self.woh =  stats.norm(loc = 0,scale = self.onodes**-0.5).rvs(random_state = 1 ,size = (self.onodes,self.hnodes))

    def train(self,input_list,targets_list):
        
        inputs = np.array(input_list,ndmin=2).T 

        hidden_inputs = np.dot(self.wih,inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs = np.dot(self.woh,hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        targets = np.array(targets_list,ndmin=2).T 

        output_errors = targets - final_outputs

        hidden_errors = np.dot(self.woh.T,output_errors)

        self.woh += self.lr * np.dot(output_errors*final_outputs*(1-final_outputs),hidden_outputs.T)
        self.wih += self.lr * np.dot(hidden_errors*hidden_outputs*(1-hidden_outputs),inputs.T)
        


    def query(self,input_list):

        inputs = np.array(input_list,ndmin=2).T 

        hidden_inputs = np.dot(self.wih,inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs = np.dot(self.woh,hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        return final_outputs


input_nodes = 784
hidden_nodes = 100 
output_nodes = 10
learning_rate = 0.3

n = Neural_network(learning_rate,hidden_nodes,output_nodes,input_nodes)

data_file = r"C:\Users\bruse\Desktop\нейросеттьэ\mnist_train.csv"

with open(data_file, "r", newline="") as file:
  reader = csv.reader(file)
  next(reader, None) 

  for all_values in reader:
    inputs = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01
    targets = np.zeros(output_nodes) + 0.01
    targets[int(all_values[0])] = 0.99
    n.train(inputs, targets)
                  
scorecard = []

test_file = r"C:\Users\bruse\Desktop\нейросеттьэ\mnist_test.csv"

with open(test_file, "r", newline="") as file:
    reader = csv.reader(file)
    next(reader, None)  

   
    for all_values in reader:
        correct_label = int(all_values[0])
        print(correct_label, "истинный маркер")
        inputs = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01
        outputs = n.query(inputs)
        label = np.argmax(outputs)
        print(label, "ответ сети")

        if label == correct_label:
            scorecard.append(1)
        else:
            scorecard.append(0)
    scorecard_array = np.asarray(scorecard)
    print ("эффективность = ", scorecard_array.sum() /scorecard_array.size)
