# MNIST Corrupted

Download and save the `mnist_corrupted` dataset into `mnist_c` folder.

https://www.tensorflow.org/datasets/catalog/mnist_corrupted

```
mnist_c/
  ├── brightness/
  ├── blur/
  ├── contrast/
  └── ...
```

Create a python virtual environment:

```
$ uv sync
```

```
# Linux
$ . .venv/bin/activate

# Windows
$ Set-ExecutionPolicy Unrestricted -Scope Process
$ .venv\Scripts\activate
```

Convert the dataset:

```
$ python main.py
```
