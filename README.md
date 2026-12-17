In prediction_model.py was a model defined and trained with the data from 'Weather Training Data.csv' and was validated with the 
data from 'Weather Test Data.csv'. Here I tried to find the optimal amount of max_leaf_nodes to prevent overfitting. For finding it 
I wrote a function that trains the model with different max_leaf_nodes values and returns the MAE with the value that was tested. 
I started with 1-100'000 and found an optimal range of 200-320. Then aimed for this range and found the optimal 
max_leaf_nodes value 208 that gave me the MAE of 2.8185504449034773. 

Then in endmodel.py was the endmodel defined with the most optimal max_leaf_nodes value that I've found and was trained with the same 
dataset. This model was validated in the end trough calculating the MAE. 

Origin of Data:
https://www.kaggle.com/datasets/arunavakrchakraborty/australia-weather-data
