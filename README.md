# CS 7643 Final Project

Collaborators: 
* Muhammad Anwar (manwar37@gatech.edu)
* Alexis Belessiotis (abelessi3@gatech.edu)
* Sajjad Hashemi (sajad@gatech.edu)
* Duckhoi Koo (dkoo36@gatech.edu)

To run the project, follow the steps below:

1. To install all dependencies start by running `pre_req.sh`, that will pull the artemis submodule and install all dependencies for it and the code.

2. Download the official_data from the link [here](https://www.google.com/url?q=https://www.artemisdataset.org/materials/artemis_official_data.zip&sa=D&source=editors&ust=1764567416821334&usg=AOvVaw3NPwNHOs4zlpmSfJ0KKotM)

3. Then extract it to `official_data` dir (create the dir if it doesn't exist already) under the project root.

4. Make sure that the Art images are placed under the dir `src/images` 
   * The full dataset (~ 34 GB) can be found [here](https://www.kaggle.com/datasets/steubk/wikiart)

5. Run the following to generate the `processed_artemis` directory

    ````
    python ./submodules/artemis/artemis/scripts/preprocess_artemis_data.py \
        -save-out-dir ./processed_artemis \
        -raw-artemis-data-csv ./official_data//artemis_dataset_release_v0.csv \
        --preprocess-for-deep-nets True
    ````

6. There is a Jupyter notebook `run_me.ipynb` and python file `main.py` which contain the basic building blocks for running the models.  

7. Dependent classes for `run_me.ipynb` and `main.py` are in the `src` dir. 

References: 
- https://www.artemisdataset.org/#code
- https://github.com/optas/artemis
- https://github.com/AaronCCWong/Show-Attend-and-Tell/
