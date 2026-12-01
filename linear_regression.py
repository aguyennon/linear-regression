import numpy as np

'''
How it works -> price = weight * size + bias 
(w = how much the price rises per extra square foot)
(b = starting price before size is counted)
    Program starts with w/b at wrong values (ex: 0 and 0) then:
        Guess prices using current w/b
        Measure how wrong the guesses are
        Nudge/Tweak w/b to be slightly less wrong
    
    After thousands of rep, w/b settle on values that fit the idea. It trains the model that way.
'''

# lets build the answer key the model will be graded on since it needs known answers to measure its guesses against

# -- parameters --
# set the seed, when result changes yk its caused by code
np.random.seed(56)
per_house = 50
# the closer the results are to the true rules, the better
TRUE_W = 150 # set default hidden rule of weight, how a size becomes a price
TRUE_B = 50000 # set default hidden rule of bias, base price added to every house
x = np.random.uniform(low=500, high=4000, size=per_house) # which house size can exist in my data (smallest and largest), every x will land between the range (HOUSE SIZE)
# noise is so that points dont sit exactly on the line since it doesnt happen with real data
noise = np.random.normal(loc=0, scale=18000, size=per_house) # loc -> center of the noise set to 0 or it alters the TRUEs, scale -> typical size of a push, size -> per house

y = TRUE_W * x + TRUE_B + noise


def predict(x, w, b):
    guessed = w * x + b
    return guessed

# mean squared error, measures loss/how wrong guesses are (big number bad guess, small number good guess)
def mse(y_true, y_pred):
    gaps = y_true - y_pred # measure the gap by subtracting the real prices array with the predicted/guessed
    squared = gaps ** 2 # send each gap to its square value

    squared_mean = np.mean(squared)
    return squared_mean


def gradients(x, y_true, y_pred):
    error = y_pred - y_true
    gradient_w = np.mean(2 * error * x) # 2 from the squaring in MSE, times error that gives you a hint of direction, times x since it weighs each house err by how much w influences that house
    gradient_b = np.mean(2 * error) # no times x for bias

    return gradient_w, gradient_b





