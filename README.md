# barpy

The goal of this repo is to develop and collect various techniques used on images of barred galaxies and make them easy to use.

I currently implemented ellipse fitting routines(see `tutorials/Ellipse_fitting.ipynb`) and Fourier-based techniques (see `tutorials/Fourier_decomposition.ipynb`). 

Note that these methods have not been thoroughly been vetted yet, but they do seem to work.



### How to install

The simplest way to use this code is to just download the `barpy.py` file, copy-paste in your project and import it directly. However, this can be prone to dependency conflicts. 

Alternatively, I recommend [git cloning](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository) this entire repository and navigating into it by running these commands in the terminal:

```
git clone https://github.com/tobiasgeron/barpy.git
cd barpy
```

and [creating a separate conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) for barpy and activating it:

```
conda create --name venv_barpy python=3.14
conda activate venv_barpy
```

Then run this command to install the correct dependencies:

```
pip install -r requirements.txt
```

This code was last tested with python 3.14.


# TODO
- Improve documentation
- Add unit tests
- Implement bar torque techniques. 