#ifndef _EVALUATION_CUH
#define _EVALUATION_CUH

__global__
void
EG_spline2dDeriv_irrational(int *ivec,
                 float *data,
                 float ustep,
                 float vstep,
                 float ustart,
                 float vstart,
                 int nuv,
                 float *results);

__global__
void
EG_spline2dDeriv_irrational_opt(int *ivec,
                 float *data,
                 float ustep,
                 float vstep,
                 float ustart,
                 float vstart,
                 int nuv,
                 float *results);

#endif