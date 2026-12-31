#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { double a,b; } Pair;
typedef struct {
    size_t begin, end, n;
    const double *grid, *x;
    Pair *out;
    int kind;
} Job;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}
static void *compute(void *arg) {
    Job j=*(Job *)arg;
    const double *x=j.x;
    size_t n=j.n;
    for (size_t k=j.begin;k<j.end;k++) {
        double t=j.grid[k], a=0,b=0;
        if (j.kind==0) {
            for (size_t i=0;i<n;i++) {
                double eta=x[2*n+i]+t, z=exp(-fabs(eta));
                double u=eta>0?x[i]-x[n+i]:x[i];
                double v=eta>0?x[n+i]:-x[n+i];
                a+=fma(u,eta,-x[n+i]*log1p(z));
                b+=fma(v,z/(1+z),u);
            }
        } else if (j.kind==1) {
            for (size_t i=0;i<n;i++) {
                double w=1/(x[n+i]+t);
                a=fma(w,x[i],a);
                b+=w;
            }
            a/=b;
            b=1/sqrt(b);
        } else {
            double factor=exp(-t), sums[8]={0}, deriv[8]={0};
            size_t i=0;
            for (;i+8<=n;i+=8) {
                for (size_t l=0;l<8;l++) {
                    double odds=x[i+l]*factor,p=1/(1+odds);
                    sums[l]+=p;
                    deriv[l]+=odds*p*p;
                }
            }
            for (;i<n;i++) {
                double odds=x[i]*factor,p=1/(1+odds);
                sums[0]+=p;
                deriv[0]+=odds*p*p;
            }
            for (int l=0;l<8;l++) {a+=sums[l];b+=deriv[l];}
            a/=n;
            b/=n;
        }
        j.out[k]=(Pair){a,b};
    }
    return NULL;
}
int main(int argc,char **argv) {
    if (argc!=5) return 1;
    int kind=!strcmp(argv[1],"logit")?0:!strcmp(argv[1],"sensitivity")?1:2;
    size_t n=strtoul(argv[2],NULL,10), grid=strtoul(argv[3],NULL,10);
    size_t workers=strtoul(argv[4],NULL,10), block=(grid+workers-1)/workers;
    size_t len=grid+n*(3-kind);
    double *data=malloc(len*sizeof(double));
    Pair *out=malloc(grid*sizeof(Pair));
    pthread_t threads[workers];
    Job jobs[workers];
    if (!data||!out||fread(data,sizeof(double),len,stdin)!=len) return 1;
    if (kind==2) for (size_t i=grid;i<len;i++) data[i]=exp(-data[i]);
    for (int run=0;run<12;run++) {
        double start=now();
        size_t count=0;
        for (size_t k=0;k<grid;k+=block) {
            jobs[count]=(Job){k,k+block<grid?k+block:grid,n,data,data+grid,out,kind};
            if (pthread_create(&threads[count],NULL,compute,&jobs[count])) return 2;
            count++;
        }
        for (size_t i=0;i<count;i++) if (pthread_join(threads[i],NULL)) return 2;
        double elapsed=now()-start;
        if (run>=3) {
            fwrite(&elapsed,sizeof(double),1,stdout);
            fwrite(out,sizeof(Pair),grid,stdout);
        }
    }
    free(data);free(out);
    return 0;
}
