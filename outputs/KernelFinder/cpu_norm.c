/* One host thread. A = weighted RMS, B = residual add, C = weighted RMS.
   Each cut finishes a pass over all rows. Both residual and output are live. */
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static float factor(const float *x, int width, float eps, int lanes) {
    float sums[8] = {0};
    int col = 0;
    for (; col <= width-lanes; col += lanes) {
        for (int k=0; k<lanes; ++k) sums[k] += x[col+k]*x[col+k];
    }
    for (; col<width; ++col) sums[0] += x[col]*x[col];
    float total=0;
    for (int k=0; k<lanes; ++k) total+=sums[k];
    return 1.0f/sqrtf(total/width+eps);
}

static void span(int first, int last, int rows, int cols, float eps, int lanes,
                 const float *restrict x, const float *restrict skip,
                 const float *restrict w1, const float *restrict w2,
                 float *restrict tmp, float *restrict res, float *restrict out) {
    for (int i=0;i<rows;++i) {
        int offset=i*cols;
        if (first==0) {
            float inv=factor(x+offset,cols,eps,lanes);
            for (int j=0;j<cols;++j) {
                float z=(x[offset+j]*inv)*w1[j];
                if (last==0) tmp[offset+j]=z;
                else res[offset+j]=z+skip[offset+j];
            }
        } else if (first==1) {
            for (int j=0;j<cols;++j) res[offset+j]=tmp[offset+j]+skip[offset+j];
        }
        if (last==2) {
            float inv=factor(res+offset,cols,eps,lanes);
            for (int j=0;j<cols;++j) out[offset+j]=(res[offset+j]*inv)*w2[j];
        }
    }
}

EXPORT void run_plan(int cuts,int rows,int cols,float eps,int lanes,int copies,
                     const float *x,const float *skip,const float *w1,const float *w2,
                     float *tmp,float *res,float *out) {
    for (int n=0;n<copies;++n) {
        int start=0;
        for(int end=0;end<3;++end) {
            if (end==2 || (cuts & (1<<end))) {
                span(start,end,rows,cols,eps,lanes,x,skip,w1,w2,tmp,res,out);
                start=end+1;
            }
        }
    }
}
