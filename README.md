# TFM_Code

I have uploaded to this repository all the files and code that are referenced 
or appear in my master thesis project. All the results presented can be reproduced 
with what I provide here. 

&nbsp;

The folder datasets contains three folders with different data split (all of them of the form: train, validation, test):
    
    -scope95_full contains the whole dataset (around 30000 data points)    
    -scope95_small contains a subset of around 4000 data points
    -scope95_toy contains less than 300 data points and is used for testing the code

The folder old contains the files from previous deliverables that I am no longer using for the project:
    
    -pipeline.py and parse_aleph.py have been only partially coded by me, and contain helper functions.
    -graphnn.py contains the model training pipeline. 
    -d2xyka_.pse contains the PyMol session mentioned in the report. 

In main:

    -aleph_classes_graph.py is used to annotate the data with ALEPH
    -automatic_tests.py contains automatic tests to ensure the code and its changes work properly
    -database_processing.py contains the data curation process
    -graph_to_pytorch.py contains the updated training pipeline, as well as the graph formation functions
    -retrieval_metrics.py contains the score function
