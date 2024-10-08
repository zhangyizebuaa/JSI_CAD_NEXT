#include <stdio.h>  
#include <stdlib.h>  
#include<string>
#include "cuda.h"
#include "cuda_runtime.h" 
#include "evaluation.cuh"
#include "jsi_cad.hpp"
#include "common/common.cuh"

#define DIM 5000
#define MAXDEG 25
#define MIN(a,b)        (((a) < (b)) ? (a) : (b))

__device__
float
BinomialCoefficient(int i, int j)
{
#define MAX_HALF_N 26
  static const float bc[((MAX_HALF_N-2)*(MAX_HALF_N-1))/2 + MAX_HALF_N - 2] =
  {15.0, 20.0, 28.0, 56.0, 70.0, 45.0, 120.0, 210.0, 252.0, 66.0,
    220.0, 495.0, 792.0, 924.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0,
    3432.0, 120.0, 560.0, 1820.0, 4368.0, 8008.0, 11440.0, 12870.0,
    153.0, 816.0, 3060.0, 8568.0, 18564.0, 31824.0, 43758.0, 48620.0,
    190.0, 1140.0, 4845.0, 15504.0, 38760.0, 77520.0, 125970.0,
    167960.0, 184756.0, 231.0, 1540.0, 7315.0, 26334.0, 74613.0,
    170544.0, 319770.0, 497420.0, 646646.0, 705432.0, 276.0, 2024.0,
    10626.0, 42504.0, 134596.0, 346104.0, 735471.0, 1307504.0,
    1961256.0, 2496144.0, 2704156.0, 325.0, 2600.0, 14950.0, 65780.0,
    230230.0, 657800.0, 1562275.0, 3124550.0, 5311735.0, 7726160.0,
    9657700.0, 10400600.0, 378.0, 3276.0, 20475.0, 98280.0, 376740.0,
    1184040.0, 3108105.0, 6906900.0, 13123110.0, 21474180.0,
    30421755.0, 37442160.0, 40116600.0, 435.0, 4060.0, 27405.0,
    142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0,
    54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0,
    496.0, 4960.0, 35960.0, 201376.0, 906192.0, 3365856.0,
    10518300.0, 28048800.0, 64512240.0, 129024480.0, 225792840.0,
    347373600.0, 471435600.0, 565722720.0, 601080390.0, 561.0,
    5984.0, 46376.0, 278256.0, 1344904.0, 5379616.0, 18156204.0,
    52451256.0, 131128140.0, 286097760.0, 548354040.0, 927983760.0,
    1391975640.0, 1855967520.0, 2203961430.0, 2333606220.0, 630.0,
    7140.0, 58905.0, 376992.0, 1947792.0, 8347680.0, 30260340.0,
    94143280.0, 254186856.0, 600805296.0, 1251677700.0, 2310789600.0,
    3796297200.0, 5567902560.0, 7307872110.0, 8597496600.0,
    9075135300.0, 703.0, 8436.0, 73815.0, 501942.0, 2760681.0,
    12620256.0, 48903492.0, 163011640.0, 472733756.0, 1203322288.0,
    2707475148.0, 5414950296.0, 9669554100.0, 15471286560.0,
    22239974430.0, 28781143380.0, 33578000610.0, 35345263800.0,
    780.0, 9880.0, 91390.0, 658008.0, 3838380.0, 18643560.0,
    76904685.0, 273438880.0, 847660528.0, 2311801440.0, 5586853480.0,
    12033222880.0, 23206929840.0, 40225345056.0, 62852101650.0,
    88732378800.0, 113380261800.0, 131282408400.0, 137846528820.0,
    861.0, 11480.0, 111930.0, 850668.0, 5245786.0, 26978328.0,
    118030185.0, 445891810.0, 1471442973.0, 4280561376.0,
    11058116888.0, 25518731280.0, 52860229080.0, 98672427616.0,
    166509721602.0, 254661927156.0, 353697121050.0, 446775310800.0,
    513791607420.0, 538257874440.0, 946.0, 13244.0, 135751.0,
    1086008.0, 7059052.0, 38320568.0, 177232627.0, 708930508.0,
    2481256778.0, 7669339132.0, 21090682613.0, 51915526432.0,
    114955808528.0, 229911617056.0, 416714805914.0, 686353797976.0,
    1029530696964.0, 1408831480056.0, 1761039350070.0,
    2012616400080.0, 2104098963720.0, 1035.0, 15180.0, 163185.0,
    1370754.0, 9366819.0, 53524680.0, 260932815.0, 1101716330.0,
    4076350421.0, 13340783196.0, 38910617655.0, 101766230790.0,
    239877544005.0, 511738760544.0, 991493848554.0, 1749695026860.0,
    2818953098830.0, 4154246671960.0, 5608233007146.0,
    6943526580276.0, 7890371113950.0, 8233430727600.0, 1128.0,
    17296.0, 194580.0, 1712304.0, 12271512.0, 73629072.0,
    377348994.0, 1677106640.0, 6540715896.0, 22595200368.0,
    69668534468.0, 192928249296.0, 482320623240.0, 1093260079344.0,
    2254848913647.0, 4244421484512.0, 7309837001104.0,
    11541847896480.0, 16735679449896.0, 22314239266528.0,
    27385657281648.0, 30957699535776.0, 32247603683100.0, 1225.0,
    19600.0, 230300.0, 2118760.0, 15890700.0, 99884400.0,
    536878650.0, 2505433700.0, 10272278170.0, 37353738800.0,
    121399651100.0, 354860518600.0, 937845656300.0, 2250829575120.0,
    4923689695575.0, 9847379391150.0, 18053528883775.0,
    30405943383200.0, 47129212243960.0, 67327446062800.0,
    88749815264600.0, 108043253365600.0, 121548660036300.0,
    126410606437752.0, 1326.0, 22100.0, 270725.0, 2598960.0,
    20358520.0, 133784560.0, 752538150.0, 3679075400.0,
    15820024220.0, 60403728840.0, 206379406870.0, 635013559600.0,
    1768966344600.0, 4481381406320.0, 10363194502115.0,
    21945588357420.0, 42671977361650.0, 76360380541900.0,
    125994627894135.0, 191991813933920.0, 270533919634160.0,
    352870329957600.0, 426384982032100.0, 477551179875952.0,
    495918532948104.0};

  int n, half_n, bc_i;

  if (i  < 0 || j  < 0) return  0.0;
  if (0 == i || 0 == j) return  1.0;
  n = i+j;
  if (1 == i || 1 == j) return (float)n;
  if (4 == n)           return  6.0;
  if (5 == n)           return 10.0;

  if (n%2) return BinomialCoefficient(i-1,j)+BinomialCoefficient(i,j-1);

  half_n = n >> 1;
  if (half_n > MAX_HALF_N)
           return BinomialCoefficient(i-1,j)+BinomialCoefficient(i,j-1);

  if (i > half_n) i = n - i;
 /* at this point we have n even,
  * MAX_HALF_N*2 >= n >= 6 and 1 < i <= n/2
  * and we grab the answer from the bc[] table.
  */
  half_n -= 2;
  bc_i = ((half_n*(half_n+1))>>1) + i - 3;
  return bc[bc_i];

#undef MAX_HALF_N
}

__device__
void EG_EvaluateQuotientRule2(int dim, int der_count, int v_stride, float *v)
{
  float F, Fs, Ft, ws, wt, wss, wtt, wst, *f, *x;
  int    i, j, n, q, ii, jj, Fn;

  // comment notation:
  //  X = value of numerator
  //  W = value of denominator
  //  F = X/W
  //  Xs = partial w.r.t. 1rst parameter
  //  Xt = partial w.r.t. 2nd parameter
  //  ...
  //

  // divide everything by the weight
  F = v[dim];
  F = 1.0/F;
  if (v_stride > dim+1) {
    i = ((der_count+1)*(der_count+2)>>1);
    x = v;
    j = dim+1;
    q = v_stride-j;
    while (i--) {
      jj = j;
      while (jj--) *x++ *= F;
      x += q;
    }
  } else {
    i = (((der_count+1)*(der_count+2))>>1)*v_stride;
    x = v;
    while (i--) *x++ *= F;
  }

  if (der_count) {
                              // first derivatives
    f  = v;                   // f = F
    x  = v + v_stride;        // x = Xs/w, x[v_stride] = Xt/w
    ws = -x[dim];             // ws = -Ws/w
    wt = -x[dim+v_stride];    // wt = -Wt/w
    j  = dim;
    while (j--) {
      F            = *f++;
      *x          += ws*F;
      x[v_stride] += wt*F;
      x++;
    }

    if (der_count > 1) {
                              // 2nd derivatives
      f  += (v_stride-dim);   // f = Fs, f[cvdim] = Ft
      x   = v + 3*v_stride;   // x = Xss, x[v_stride] = Xst, x[2*v_stride] = Xtt
      wss = -x[dim];          // wss = -wss/W
      wst = -x[v_stride+dim]; // wst = -Wst/W
      n   = 2*v_stride;
      wtt = -x[n+dim];        // wtt = -Wtt/w
      j   = dim;
      while (j--) {
        F            = *v++;
        Ft           = f[v_stride];
        Fs           = *f++;
        *x          += wss*F + 2.0*ws*Fs;     // Dss
        x[v_stride] += wst*F + wt*Fs + ws*Ft; // Dst
        x[n]        += wtt*F + 2.0*wt*Ft;     // Dtt
        x++;
      }

      if (der_count > 2) {
        // general loop for higher derivatives
        v -= dim;               // restore v pointer to input value
        f  = v + 6*v_stride;    // f = Xsss
        for (n = 3; n <= der_count; n++) {
          for (j = 0; j <= n; j++ ) {
            // f = Ds^i Dt^j
            i = n-j;
            for (ii = 0; ii <= i; ii++) {
              ws = BinomialCoefficient(ii,i-ii);
              for (jj = ii?0:1; jj <= j; jj++) {
                q  = ii+jj;
                Fn = ((q*(q+1))/2 + jj)*v_stride+dim;
                // wt = -(i choose ii)*(j choose jj)*W(ii,jj)
                wt = -ws*BinomialCoefficient(jj,j-jj)*v[Fn];
                q  = n-q;
                Fn = ((q*(q+1))/2 + j-jj)*v_stride; // X(i-ii,j-jj) = v[Fn]
                for (q = 0; q < dim; q++) f[q] += wt*v[Fn+q];
              }
            }
            f += v_stride;
          }
        }
      }
    }
  }

}

__device__
int  //计算节点矢量中距离给定参数最近的节点索引
FindSpan(int nKnots,   
         int degree,   
         float u,    
         float *U)
{
  int n, low, mid, high;
  
  if (u <= U[degree]) return degree;
  n = nKnots - degree - 1;    //control points个数
  if (u >= U[n]) return n-1;
  
  low  = degree;
  high = n;
  mid  = (low+high)/2;
  while ((u < U[mid]) || (u >= U[mid+1])) {
    if (u < U[mid]) {
      high = mid;
    } else {
      low  = mid;
    }
    mid = (low+high)/2;
  }
  
  return mid;
}

__device__
void
DersBasisFuns(int i,        //span结果
              int p,        //阶数
              float u,     //参数值
              float *knot, //knots向量
              int der,     //导数最高阶数（2阶导）
              float **ders) //ders[0][0],...,[0][p] 基函数值
                             //ders[1][0],...,[1][p] 一阶导
                             //der[2][0],...,[2][p] 二阶导
{
  int    j, k, j1, j2, r, s1, s2, rk, pk;
  float d, saved, temp, ndu[MAXDEG+1][MAXDEG+1];
  float a[2][MAXDEG+1], left[MAXDEG+1], right[MAXDEG+1];
  
  ndu[0][0] = 1.0;
  for (j = 1; j <= p; j++) {
    left[j]  = u - knot[i+1-j];
    right[j] = knot[i+j] - u;
    saved = 0.0;
    for (r = 0; r < j; r++) {
      ndu[j][r] = right[r+1] + left[j-r];
      temp      = ndu[r][j-1]/ndu[j][r];
      ndu[r][j] = saved + right[r+1]*temp;
      saved     = left[j-r]*temp;
    }
    ndu[j][j] = saved;
  }
  
  for (j = 0; j <= p; j++) ders[0][j] = ndu[j][p];  /* basis function */
  
  /* compute derivatives */
  for (r = 0; r <= p; r++ ) {
    s1      = 0;
    s2      = 1;
    a[0][0] = 1.0;
    /* compute k'th derivative */
    for (k = 1; k <= der; k++ ) {
      d  = 0.0;
      rk = r - k;
      pk = p - k;
      if (r >= k) {
        a[s2][0] = a[s1][0]/ndu[pk+1][rk];
        d        = a[s2][0]*ndu[rk][pk];
      }
      j1 = rk >= -1  ? 1   : -rk;
      j2 = (r-1<=pk) ? k-1 : p-r;
      for (j = j1; j <= j2; j++) {
        a[s2][j] = (a[s1][j]-a[s1][j-1])/ndu[pk+1][rk+j];
        d       +=  a[s2][j]*ndu[rk+j][pk];
      }
      if (r <= pk) {
        a[s2][k] = -a[s1][k-1]/ndu[pk+1][r];
        d       +=  a[s2][k]*ndu[r][pk];
      }
      ders[k][r] = d;
      /* switch rows */
      j  = s1;
      s1 = s2;
      s2 = j;
    }
  }
  
  r = p;
  for (k = 1; k <= der; k++) {
    for (j = 0; j <= p; j++ ) ders[k][j] *= r;
    r *= p - k;
  }
  
}


__global__
void
EG_spline2dDeriv_irrational(int *ivec,  //flags 0和2可能分别表示非有理/有理（是否使用权重）
                 			//U向Degree
                 			//U向控制点Control Point数
                 			//U向Knot数
                 			//V向Degree
                 			//V向控制点Control Point数
                 			//V向Knot数
                 float *data, //u向knots
                 			//v向knots
                 			//控制点（x1,y1,z1,x2,y2,z2，排列顺序需进一步明确）
                 			//权重
                 float ustep,
                 float vstep,
                 float ustart,
                 float vstart,
                 int nuv,
                 float *results) //(x,y,z)
    							//(dxu,dyu,dzu)(dxv,dyv,dzv)
    							//(dxuu,dyuu,duu)(dxuv,dyuv,dzuv)(dxvv, dyvv, dzvv)
{
  int idx = threadIdx.x + blockDim.x * blockIdx.x;
  int idy = threadIdx.y + blockDim.y * blockIdx.y;

  if (idx < nuv && idy < nuv) {

    int offset = idx + idy * nuv;
    float U = ustep * idx + ustart;
    float V = vstep * idy + vstart;
    
    int    flat, rat, der = 2;
    int    i, j, k, l, m, s, degu, degv, nKu, nKv, nCPu, spanu, spanv, du, dv;
    float *Kv, *CP, *w, *NderU[MAXDEG+1], *NderV[MAXDEG+1];
    float Nu[MAXDEG+1][MAXDEG+1], Nv[MAXDEG+1][MAXDEG+1], temp[4*MAXDEG];
    float v[24];  /* note: v is sized for der <= 2! */
    //float deriv[24];
    
  
    flat = ivec[0]&1;
    rat  = ivec[0]&2;
    degu = ivec[1];
    nCPu = ivec[2];
    nKu  = ivec[3];
    degv = ivec[4];
    nKv  = ivec[6];
    Kv   = data + ivec[3];
    CP   = data + ivec[3] + ivec[6];
    w    = CP   + 3*ivec[2]*ivec[5];
    du   = MIN(der, degu);
    dv   = MIN(der, degv);

    float *deriv;

    if (rat == 0) {
      deriv = results + offset * 18;
    } else {
      deriv = results + offset * 24;
      printf(" EG_spline2dDeriv: flag = rational but called irrational kernel!\n");
    }

    for (m = l = 0; l <= der; l++)
        for (k = 0; k <= der-l; k++, m++) {
        deriv[3*m  ] = deriv[3*m+1] = deriv[3*m+2] = 0.0;
            v[4*m  ] =     v[4*m+1] =     v[4*m+2] = v[4*m+3] = 0.0;
        }
    if (flat == 0)
        if ((ivec[0]&12) != 0) {
        printf(" EG_spline2dDeriv: flag = %d!\n", ivec[0]);
        return;
        }
    if (degu >= MAXDEG) {
        printf(" EG_spline2dDeriv: degreeU %d >= %d!\n", degu, MAXDEG);
        return;
    }
    if (degv >= MAXDEG) {
        printf(" EG_spline2dDeriv: degreeV %d >= %d!\n", degv, MAXDEG);
        return;
    }
    for (i = 0; i <= degu; i++) NderU[i] = &Nu[i][0];
    for (i = 0; i <= degv; i++) NderV[i] = &Nv[i][0];
    
    spanu = FindSpan(nKu, degu, U, data);
    DersBasisFuns(spanu,  degu, U, data, du, NderU);
    spanv = FindSpan(nKv, degv, V, Kv);
    DersBasisFuns(spanv,  degv, V, Kv,   dv, NderV);

    if (rat == 0) {
        //v方向的l阶导,u方向的k阶导，l+k = der(2)
        //(l,k) (0,0)(0,1)(0,2)(1,0)(1,1)(2,0)
        for (m = l = 0; l <= dv; l++)
        for (k = 0; k <= der-l; k++, m++) {
            if (k > du) continue;
            for (s = 0; s <= degv; s++) {
            temp[3*s] = temp[3*s+1] = temp[3*s+2] = 0.0;
            for (j = 0; j <= degu; j++) {
                //找对应的的control point?
                //nknots = nCP + deg + 1
                i            = spanu-degu+j + nCPu*(spanv-degv+s);
                temp[3*s  ] += Nu[k][j]*CP[3*i  ];
                temp[3*s+1] += Nu[k][j]*CP[3*i+1];
                temp[3*s+2] += Nu[k][j]*CP[3*i+2];
            }
            }
            for (s = 0; s <= degv;  s++) {
            deriv[3*m  ] += Nv[l][s]*temp[3*s  ];
            deriv[3*m+1] += Nv[l][s]*temp[3*s+1];
            deriv[3*m+2] += Nv[l][s]*temp[3*s+2];
            }
        }
        /* reorder to match EGADS (der = 2) */
        temp[0]   = deriv[ 6];
        temp[1]   = deriv[ 7];
        temp[2]   = deriv[ 8];
        deriv[ 6] = deriv[ 9];
        deriv[ 7] = deriv[10];
        deriv[ 8] = deriv[11];
        deriv[ 9] = temp[0];
        deriv[10] = temp[1];
        deriv[11] = temp[2];
        // results[offset * 18    ] = deriv[0];
        // results[offset * 18 + 1] = deriv[1];
        // results[offset * 18 + 2] = deriv[2];
        // results[offset * 18 + 3] = deriv[3];
        // results[offset * 18 + 4] = deriv[4];
        // results[offset * 18 + 5] = deriv[5];
        // results[offset * 18 + 6] = deriv[6];
        // results[offset * 18 + 7] = deriv[7];
        // results[offset * 18 + 8] = deriv[8];
        // results[offset * 18 + 9] = deriv[9];
        // results[offset * 18 + 10] = deriv[10];
        // results[offset * 18 + 11] = deriv[11];
        // results[offset * 18 + 12] = deriv[12];
        // results[offset * 18 + 13] = deriv[13];
        // results[offset * 18 + 14] = deriv[14];
        // results[offset * 18 + 15] = deriv[15];
        // results[offset * 18 + 16] = deriv[16];
        // results[offset * 18 + 17] = deriv[17];
        
    } else {

        for (m = l = 0; l <= dv; l++)
        for (k = 0; k <= der-l; k++, m++) {
            if (k > du) continue;
            for (s = 0; s <= degv; s++) {
            temp[4*s  ] = temp[4*s+1] = temp[4*s+2] = temp[4*s+3] = 0.0;
            for (j = 0; j <= degu; j++) {
                i            = spanu-degu+j + nCPu*(spanv-degv+s);
                temp[4*s  ] += Nu[k][j]*w[i]*CP[3*i  ];
                temp[4*s+1] += Nu[k][j]*w[i]*CP[3*i+1];
                temp[4*s+2] += Nu[k][j]*w[i]*CP[3*i+2];
                temp[4*s+3] += Nu[k][j]*w[i];
            }
            }
            for (s = 0; s <= degv;  s++) {
            v[4*m  ] += Nv[l][s]*temp[4*s  ];
            v[4*m+1] += Nv[l][s]*temp[4*s+1];
            v[4*m+2] += Nv[l][s]*temp[4*s+2];
            v[4*m+3] += Nv[l][s]*temp[4*s+3];
            }
        }
        /* reorder to match EGADS (der = 2) */
        //(x,y,z)
        //(dxu,dyu,dzu)(dxuu,dyuu,duu)
        //(dxv,dyv,dzv)(dxuv,dyuv,dzuv)(dxvv, dyvv, dzvv)
        //转换成
        //(x,y,z)
        //(dxu,dyu,dzu)(dxv,dyv,dzv)
        //(dxuu,dyuu,duu)(dxuv,dyuv,dzuv)(dxvv, dyvv, dzvv)
        temp[0] = v[ 8];
        temp[1] = v[ 9];
        temp[2] = v[10];
        temp[3] = v[11];
        v[ 8]   = v[12];
        v[ 9]   = v[13];
        v[10]   = v[14];
        v[11]   = v[15];
        v[12]   = temp[0];
        v[13]   = temp[1];
        v[14]   = temp[2];
        v[15]   = temp[3];
        EG_EvaluateQuotientRule2(3, der, 4, v);
        for (m = l = 0; l <= der; l++)
        for (k = 0; k <= der-l; k++, m++) {
            deriv[3*m  ] = v[4*m  ];
            deriv[3*m+1] = v[4*m+1];
            deriv[3*m+2] = v[4*m+2];
        }
    }
    //printf("\nthread %d  u = %lf, v = %lf, results %lf\n", offset, U, V, deriv[0]);
    // printf("[%d,%d]<%d>(%lf,%lf) [%lf, %lf, %lf]\n", idx, idy, offset, U, V, deriv[0], deriv[1], deriv[2]);
  }
}

#define MAX_DER 2
#define BLOCK_DIM 16

__global__ void EG_spline2dDeriv_irrational_opt(
    int *ivec, // flags 0和2可能分别表示非有理/有理（是否使用权重）
               // U向Degree
               // U向控制点Control Point数
               // U向Knot数
               // V向Degree
               // V向控制点Control Point数
               // V向Knot数
    float *data, // u向knots
                  // v向knots
                  //控制点（x1,y1,z1,x2,y2,z2，排列顺序需进一步明确）
                  //权重
    float ustep,
    float vstep,
    float ustart,
    float vstart,
    int nuv,
    int ystart,
    int yend,
    float *results)   //(x,y,z)
                       //(dxu,dyu,dzu)(dxv,dyv,dzv)
                       //(dxuu,dyuu,duu)(dxuv,dyuv,dzuv)(dxvv, dyvv, dzvv)
{
  // manual calc idx and idy
  int block_x_start = blockDim.x * blockIdx.x;
  int block_y_start = blockDim.y * blockIdx.y + ystart;
  int block_x_size = MIN(blockDim.x, nuv - block_x_start);
  int block_y_size = MIN(blockDim.y, yend - block_y_start);

  int block_scope_id = threadIdx.x + blockDim.x * threadIdx.y;
  int block_x_id = block_scope_id % block_x_size;
  int block_y_id = block_scope_id / block_x_size;

  int idx = block_x_start + block_x_id;
  int idy = block_y_start + block_y_id;

  // bug: maybe whole block is broken
  if (block_y_id < block_y_size) {
    int offset = idx + idy * nuv;
    float U = ustep * idx + ustart;
    float V = vstep * idy + vstart;

    const int der = MAX_DER;
    int flat, rat;
    int i, j, k, l, m, s, degu, degv, nKu, nKv, nCPu, spanu, spanv, du, dv;
    float *Kv, *CP;

    // v1: change memory size, in rational only use less than der of Nu
    // Basis function value of u and v direction, index=(degree, i)
    // v5: share Nu and Nv
    __shared__ float sNu[BLOCK_DIM][MAX_DER + 1][MAXDEG + 1], sNv[BLOCK_DIM][MAX_DER + 1][MAXDEG + 1];
    float (*Nu)[MAXDEG + 1] = sNu[block_x_id];
    float (*Nv)[MAXDEG + 1] = sNv[block_y_id];
    
    // pointer to Nu and Nv
    float *NderU[MAX_DER + 1], *NderV[MAX_DER + 1];

    flat = ivec[0] & 1;
    rat = ivec[0] & 2;
    degu = ivec[1];
    nCPu = ivec[2];
    nKu = ivec[3];
    degv = ivec[4];
    nKv = ivec[6];
    Kv = data + ivec[3];
    CP = data + ivec[3] + ivec[6];
    du = MIN(der, degu);
    dv = MIN(der, degv);

    float *deriv;

    if (rat == 0) {
      deriv = results + offset * 18;
    } else {
      printf(" EG_spline2dDeriv: flag = rational but called irrational kernel!\n");
    }

    if (flat == 0)
      if ((ivec[0] & 12) != 0) {
        printf(" EG_spline2dDeriv: flag = %d!\n", ivec[0]);
        return;
      }
    if (degu >= MAXDEG) {
      printf(" EG_spline2dDeriv: degreeU %d >= %d!\n", degu, MAXDEG);
      return;
    }
    if (degv >= MAXDEG) {
      printf(" EG_spline2dDeriv: degreeV %d >= %d!\n", degv, MAXDEG);
      return;
    }


    spanu = FindSpan(nKu, degu, U, data);
    spanv = FindSpan(nKv, degv, V, Kv);

    // v5: reuse
    // v6: optimize warp
    if (block_scope_id < block_x_size) {
      int newId = block_scope_id;
      int newIdx = newId + block_x_start;
      float newU = ustep * newIdx + ustart;
      int span = FindSpan(nKu, degu, newU, data);
      for (i = 0; i <= du; i++)
        NderU[i] = &sNu[newId][i][0];
      DersBasisFuns(span, degu, newU, data, du, NderU);
    }

    // v6: optimize warp, allow 2 wraps to execute it
    int shift_base = (block_x_size * block_y_size) > 64 ? 32 : 0;
    if (block_scope_id >= shift_base && block_scope_id - shift_base < block_y_size) {
      int newId = block_scope_id - shift_base;
      int newIdy = newId + block_y_start;
      float newV = vstep * newIdy + vstart;
      int span = FindSpan(nKv, degv, newV, Kv);
      for (i = 0; i <= dv; i++)
        NderV[i] = &sNv[newId][i][0];
      DersBasisFuns(span, degv, newV, Kv, dv, NderV);
    }
    __syncthreads();
    

    if (rat == 0) {
      // v方向的l阶导,u方向的k阶导，l+k = der(2)
      //(l,k) (0,0)(0,1)(0,2)(1,0)(1,1)(2,0)
      for (m = l = 0; l <= dv; l++) {
        for (k = 0; k <= der - l; k++, m++) {
          if (k > du)
            continue;
          // v3: restore to v1, split the loop for locality
          float temp_derive_x = 0;
          float temp_derive_y = 0;
          float temp_derive_z = 0;
          for (s = 0; s <= degv; s++) {
            float temp_x = 0;
            float temp_y = 0;
            float temp_z = 0;
            for (j = 0; j <= degu; j++) {
              //找对应的的control point?
              // nknots = nCP + deg + 1
              i = spanu - degu + j + nCPu * (spanv - degv + s);
              temp_x += Nu[k][j] * CP[3 * i];
              temp_y += Nu[k][j] * CP[3 * i + 1];
              temp_z += Nu[k][j] * CP[3 * i + 2];
            }
            temp_derive_x += Nv[l][s] * temp_x;
            temp_derive_y += Nv[l][s] * temp_y;
            temp_derive_z += Nv[l][s] * temp_z;
          }
          deriv[3 * m] = temp_derive_x;
          deriv[3 * m + 1] = temp_derive_y;
          deriv[3 * m + 2] = temp_derive_z;
        }
      }
      /* reorder to match EGADS (der = 2) */
      float tmp0 = deriv[6];
      float tmp1 = deriv[7];
      float tmp2 = deriv[8];
      deriv[6] = deriv[9];
      deriv[7] = deriv[10];
      deriv[8] = deriv[11];
      deriv[9] = tmp0;
      deriv[10] = tmp1;
      deriv[11] = tmp2;
    }
  }
}

void evalWithCuda(int *ivec, float *data, int ndata, float ustep, float vstep, float ustart, float vstart, int nuv, float *results){
    int *d_ivec;
    float *d_data;
    float *d_results;

    checkError(cudaMalloc((void**)&d_ivec, 7 * sizeof(int)), "493");
    checkError(cudaMalloc((void**)&d_data, ndata * sizeof(float)), "494");
    checkError(cudaMalloc((void**)&d_results, ONE_UV_SIZE * nuv * nuv *  sizeof(float)), "496");

// v7: pipeline
#define PIPELINE_SIZE 4
    int pipeline_split_size = (nuv + PIPELINE_SIZE - 1) / PIPELINE_SIZE;

    cudaStream_t computeStream[PIPELINE_SIZE];
    for (int i = 0; i < PIPELINE_SIZE; i++) {
      cudaStreamCreate(&computeStream[i]);
    }
    cudaEvent_t streamFinish[PIPELINE_SIZE];
    for (int i = 0; i < PIPELINE_SIZE; i++) {
      cudaEventCreate(&streamFinish[i]);
    }

    cudaEvent_t startComputeTime, endComputeTime;
    cudaEventCreate(&startComputeTime);
    cudaEventCreate(&endComputeTime);

    cudaDeviceSynchronize();
    cudaEventRecord(startComputeTime, 0);
    long t1 = clock();
    checkError(cudaMemcpy(d_ivec, ivec, 7 * sizeof(int), cudaMemcpyHostToDevice), "498");
    checkError(cudaMemcpy(d_data, data, ndata * sizeof(float), cudaMemcpyHostToDevice), "499");

    for (int i = 0; i < PIPELINE_SIZE; i++) {
      int ystart = pipeline_split_size * i;
      int yend = MIN(nuv, pipeline_split_size * (i+1));
      int split_size = MIN(pipeline_split_size, nuv - pipeline_split_size * i);

      dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
      dim3 dimGrid((nuv + dimBlock.x - 1) / dimBlock.x, (split_size + dimBlock.y - 1) / dimBlock.y);
      // printf("%d -> %d\n", ystart, yend);
      
      EG_spline2dDeriv_irrational_opt<<<dimGrid, dimBlock, 0, computeStream[i]>>>(d_ivec, d_data, ustep, vstep, ustart, vstart, nuv, ystart, yend, d_results);
      checkError(cudaMemcpyAsync(results + ONE_UV_SIZE * nuv * pipeline_split_size * i, d_results + ONE_UV_SIZE * nuv * pipeline_split_size * i , ONE_UV_SIZE * nuv * split_size * sizeof(float), cudaMemcpyDeviceToHost, computeStream[i]), "cudaMemcpyDeviceToHostAsync");
      cudaEventRecord(streamFinish[i], computeStream[i]);
    }

    for (int i = 0; i < PIPELINE_SIZE; i++) {
      cudaStreamSynchronize(computeStream[i]);
    }
    long t2 = clock();
    cudaEventRecord(endComputeTime, 0);

    cudaEventSynchronize(endComputeTime);
    
    float totalComputeTime;
    cudaEventElapsedTime(&totalComputeTime, startComputeTime, endComputeTime);
    
    printf("opted time (GPU) : %f ms\n", totalComputeTime);

    cudaFree(d_data);
    cudaFree(d_ivec);
    cudaFree(d_results);
}
