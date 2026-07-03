import numpy as np
import sklearn

# You are allowed to import any submodules of numpy or sklearn e.g. sklearn.metrics.accuracy_score to calculate accuracy of a learnt model
# You are not allowed to use other libraries such as scipy, keras, tensorflow etc

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_map, my_params etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here

################################
# Non Editable Region Starting #
################################
def my_map( X ):
################################
#  Non Editable Region Ending  #
################################
	# X: shape (n, 32), values in {0, 1}
	# Returns: shape (n, 288)
 
	# Step 1: {0,1} → {+1,−1} representation  (ĉᵢ = 1 − 2cᵢ)
	X_pm = 1.0 - 2.0 * X                     # shape (n, 32)
 
	# Step 2: Separate even-indexed (0,2,4,...,30) and odd-indexed (1,3,...,31) bits
	X_E = X_pm[:, 0::2]                       # shape (n, 16)
	X_O = X_pm[:, 1::2]                       # shape (n, 16)
 
	# Step 3: Compute all 16×16 = 256 pairwise cross-products ĉ_i·ĉ_j (i∈E, j∈O)
	
	X_cross = (X_E[:, :, None] * X_O[:, None, :]).reshape(X.shape[0], 256)
 
	# Step 4: Concatenate [cross-products | even linear | odd linear]
	X_map = np.concatenate([X_cross, 16*X_E, 16*X_O], axis=1)  # shape (n, 288)
 
	# Use this method to map raw features to proper embeddings
	# Your embeddings will be used to train a linear SVM model
	
	return X_map

################################
# Non Editable Region Starting #
################################
def my_params( X_map, X_raw, y ):
################################
#  Non Editable Region Ending  #
################################
	my_params = {
		'loss': 'squared_hinge',
		'C': 1.0,
		'tol': 1e-5,
		'max_iter': 1000,
	}
	# Use this method to return your preferred hyperparameters
	# The original and mapped train features and train labels have been supplied in case you wish to perform hyperparameter turning via validation.
	# You may ignore the inputs and provide fixed values of the hyperparameters that you found to work well on the public train/test set.
	# You need not set every single hyperparameter. The ones you do not set will be set to their default value. Please refer to the API for sklearn.svm.LinearSVC for the default values.
	
	return my_params

