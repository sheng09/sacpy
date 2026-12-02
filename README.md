SACPY
=====

- sheng.wang(at)eaps.ethz.ch

# How to install

1. Clone [sacpy]() into your directory.

```
cd ~/<your_directory> 
git clone https://github.com/sheng09/sacpy.git
```

2. Configure your [PYTHONPATH](https://docs.python.org/2/using/cmdline.html#envvar-PYTHONPATH). Add below line into your `~/.bash_profile`, or `~/.bash_rc`, etc. 

```
export PATH="<your_directory>:${PYTHONPATH}" # for sh, bash
setenv PATH "<your_directory>:${PYTHONPATH}" # for csh
```

3. Keep updating

Update [sacpy]() to lastest version. Please keep updating often for less bugs, and new features, functions, etc.

```
cd ~/<your_directory> 
git pull origin master
```

# Manuals and Examples

-  Computing Coda-Correlations: [click here](examples/coda-correlation-example/README.md)