#include <math.h>
#include <stdio.h>
#include <time.h>

enum { N = 26, GRID = 16384 };
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

int main(void) {
    struct { unsigned y,n; double base; } arms[N];
    double delta[N], variance[N], out[GRID][2];
    char line[256];
    if (!fgets(line,sizeof line,stdin)) return 1;
    for (int i=0; i<N; i++) {
        unsigned y,n,q,c;
        if (!fgets(line,sizeof line,stdin) ||
            sscanf(line,"%*[^,],%u,%u,%u,%u",&y,&n,&q,&c)!=4) return 1;
        arms[i].y=y;
        arms[i].n=n;
        arms[i].base=log((double)q/(c-q));
        delta[i]=log((double)y/(n-y))-arms[i].base;
        variance[i]=1./y+1./(n-y)+1./q+1./(c-q);
    }
    for (int profile=0; profile<2; profile++) {
        for (int run=0; run<12; run++) {
            double start=now();
            for (int j=0; j<GRID; j++) {
                double s=0,w=0;
                if (profile) {
                    double tau2=(double)j/GRID;
                    for (int i=0; i<N; i++) {
                        double a=1./(variance[i]+tau2);
                        w+=a;
                        s=fma(delta[i],a,s);
                    }
                    out[j][0]=s/w;
                    out[j][1]=1./sqrt(w);
                } else {
                    double theta=(j-8192)/4096.;
                    for (int i=0; i<N; i++) {
                        double x=theta+arms[i].base,z=exp(-fabs(x)),y=arms[i].y,n=arms[i].n;
                        double a=x>0?y-n:y;
                        s+=a*x-n*log1p(z);
                        w+=x>0?a+n*(z/(1+z)):a-n*(z/(1+z));
                    }
                    out[j][0]=s;
                    out[j][1]=w;
                }
            }
            double elapsed=now()-start, a=0,b=0;
            long long ca=0,cb=0;
            for (int j=0; j<GRID; j++) {
                a+=out[j][0]; b+=out[j][1];
                ca+=llrint(out[j][0]*1e6); cb+=llrint(out[j][1]*1e6);
            }
            fprintf(run>=3?stdout:stderr,"%.10f %.17g %.17g %lld %lld\n",elapsed,a,b,ca,cb);
        }
    }
}
