# Instructions for using the Dockerfiles

To build these dockerfiles go to the Gluon-TS root directory and enter this command:

```bash 
docker build . -f examples/dockerfiles/<dockerfile>
```

Or alternatively in the current directory:

```bash
docker build ../.. -f <dockerfile>
```

The built images are compatible with sagemaker.
For more information about the shell and the available params, see the [shell documentation](https://github.com/awslabs/gluonts/tree/dev/src/gluonts/shell).


## How to choose between the dockerfiles

* Dockerfile
    - Gluon-TS models using CPU.
* Dockerfile.r
    - This provides dependencies for models defined in [gluonts.ext.r_forecast](https://ts.gluon.ai/stable/api/gluonts/gluonts.ext.r_forecast.html).
