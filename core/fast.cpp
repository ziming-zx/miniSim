// Two- and three-component block Jacobi scaling and block ILU(0) BiCGSTAB.
// All buffers owned by the caller are borrowed only for the duration of the call.
#include <vector>
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <cstdint>
#define API extern "C" __declspec(dllexport)
#include "fluid_kernels.h"
struct Vec2 {
    double x,y;
    Vec2 scaled(double) const {return {x*1e6,y};}
    Vec2 operator+(Vec2 b) const {return {x+b.x,y+b.y};}
    Vec2 operator-(Vec2 b) const {return {x-b.x,y-b.y};}
    Vec2 operator*(double s) const {return {x*s,y*s};}
    double dot(Vec2 b) const {return x*b.x+y*b.y;}
};
struct Mat2 {
    Vec2 a,b;
    static Mat2 load(const double* p,int w,double) {
        return {{p[0]*1e6,p[1]},{p[w]*1e6,p[w+1]}};
    }
    Vec2 operator*(Vec2 v) const {return {a.dot(v),b.dot(v)};}
    Mat2 operator-(Mat2 v) const {return {a-v.a,b-v.b};}
    Mat2 packed() const {return *this;}
    Vec2 mul(const Vec2 &v) const {return (*this)*v;}
    Mat2 inverse() const {
        double s=1/(a.x*b.y-a.y*b.x);
        return {{b.y*s,-a.y*s},{-b.x*s,a.x*s}};
    }
    Mat2 operator*(Mat2 m) const {
        Vec2 l={m.a.x,m.b.x},r={m.a.y,m.b.y};
        return {{a.dot(l),a.dot(r)},{b.dot(l),b.dot(r)}};
    }
};
struct Vec {
    Vec scaled(double s) const {return {x*1e6,y,z*s};}
    double x,y,z;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double s) const {return {x*s,y*s,z*s};}
    double dot(Vec b) const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Mat {
    Vec a,b,c;
    static Mat load(const double* p,int w,double s){
        return {{p[0]*1e6,p[1],p[2]*s},{p[w]*1e6,p[w+1],p[w+2]*s},
                {p[2*w]*1e6,p[2*w+1],p[2*w+2]*s}};
    }
    Vec operator*(Vec v) const {return {a.dot(v),b.dot(v),c.dot(v)};}
    Mat operator-(Mat v) const {return {a-v.a,b-v.b,c-v.c};}
    Mat transpose() const {return {{a.x,b.x,c.x},{a.y,b.y,c.y},{a.z,b.z,c.z}};}
    Mat packed() const {return transpose();}
    // Three output components in parallel. Lane 3 is unused. The last load
    // starts at entry 5, so even the final block needs no tail padding.
    __forceinline Vec mul(const Vec& v) const {
        const double* m=reinterpret_cast<const double*>(this);
        auto x=_mm256_mul_pd(_mm256_loadu_pd(m),_mm256_set1_pd(v.x));
        auto y=_mm256_mul_pd(_mm256_loadu_pd(m+3),_mm256_set1_pd(v.y));
        auto z=_mm256_permute4x64_pd(_mm256_loadu_pd(m+5),_MM_SHUFFLE(0,3,2,1));
        auto r=_mm256_add_pd(_mm256_add_pd(x,y),_mm256_mul_pd(z,_mm256_set1_pd(v.z)));
        double tmp[4];
        _mm256_storeu_pd(tmp,r);
        return {tmp[0],tmp[1],tmp[2]};
    }
    Mat inverse() const {
        Vec d=b.cross(c);
        double s=1/a.dot(d);
        return Mat{d*s,c.cross(a)*s,a.cross(b)*s}.transpose();
    }
    Mat operator*(const Mat &m) const {
        Mat t=m.transpose();
        return Mat{t*a,t*b,t*c};
    }
};
static_assert(sizeof(Mat)==9*sizeof(double));
template<class V> static double dot(const std::vector<V> &a,const std::vector<V> &b){
    double s=0;
    for(size_t i=0;i<a.size();i++) s+=a[i].dot(b[i]);
    return s;
}
template<class Mat,class Vec>
void scale_rows(int n,const int *ptr,const int *col,const double *raw,const Vec *r,
                const uint8_t *freegas,Mat* a,Vec* b,const int* diag,int threads){
    constexpr int nv=sizeof(Vec)/sizeof(double);
    #pragma omp parallel for num_threads(threads) if(threads>1)
    for(int i=0;i<n;i++){
        const int width=nv*(ptr[i+1]-ptr[i]);
        for(int k=ptr[i];k<ptr[i+1];k++){
            const double* row=raw+nv*nv*ptr[i]+nv*(k-ptr[i]);
            a[k]=Mat::load(row,width,freegas[col[k]]?1.:100.);
        }
        const Mat d=a[diag[i]].inverse();
        b[i]=(d*r[i])*(-1);
        for(int k=ptr[i];k<ptr[i+1];k++) a[k]=d*a[k];
    }
}
API void scale_system(int n,const int* ptr,const int* col,const double* raw,
        const void* r,const uint8_t* flags,void* a,void* b,const int* diag,int nv,int threads){
    if(nv==2)scale_rows(n,ptr,col,raw,(const Vec2*)r,flags,(Mat2*)a,(Vec2*)b,diag,threads);
    else scale_rows(n,ptr,col,raw,(const Vec*)r,flags,(Mat*)a,(Vec*)b,diag,threads);
}
template<class Mat>
static void factor_blocks(int n,const int *ptr,const int *col,const int *diag,
        const Mat *a,Mat *lu,bool split,std::vector<Mat>& diagonal,
        std::vector<Mat>& correction,std::vector<int>& first,std::vector<int>& targets){
    std::copy(a,a+ptr[n],lu);
    for(int i=0;i<n;i++){
        for(int k=ptr[i];k<diag[i];k++){
            int j=col[k], h=k+1;
            Mat l=lu[k]*lu[diag[j]];
            lu[k]=l;
            for(int u=diag[j]+1;u<ptr[j+1];u++){
                while(h<ptr[i+1] && col[h]<col[u]) ++h;
                if(h==ptr[i+1]) break;
                if(col[h]==col[u]){
                    Mat delta=l*lu[u];
                    lu[h]=lu[h]-delta;
                    if(split && col[h]!=i){
                        targets.push_back(col[h]);
                        correction.push_back(delta);
                    }
                }
            }
        }
        if(split){
            diagonal[i]=lu[diag[i]];
            first[i+1]=int(targets.size());
        }
        lu[diag[i]]=lu[diag[i]].inverse();
    }
}

template<class Mat,class Vec>
static void apply_blocks(int n,const int *ptr,const int *col,const int *diag,
        const Mat *lu,const Vec *f,Vec *y){
    for(int i=0;i<n;i++){
        Vec q=f[i];
        for(int k=ptr[i];k<diag[i];k++) q=q-lu[k]*y[col[k]];
        y[i]=q;
    }
    for(int i=n-1;i>=0;i--){
        Vec q=y[i];
        for(int k=diag[i]+1;k<ptr[i+1];k++) q=q-lu[k]*y[col[k]];
        y[i]=lu[diag[i]]*q;
    }
}

API void ilu3_factor(int n,const int *ptr,const int *col,const int *diag,
                     const Mat *a,Mat *lu){
    std::vector<Mat> diagonal,correction;
    std::vector<int> first,targets;
    factor_blocks(n,ptr,col,diag,a,lu,false,diagonal,correction,first,targets);
}
API void ilu3_apply(int n,const int *ptr,const int *col,const int *diag,
                    const Mat *lu,const Vec *f,Vec *y){
    apply_blocks(n,ptr,col,diag,lu,f,y);
}

// Sorted columns, one block per cell pair. Work arrays are owned by FixedCSR.
template<class Mat,class Vec> int solve(int n,const int *ptr,const int *col,const double *raw,
                   const Vec *r,const uint8_t *freegas,Vec *out,double tol,
                   Mat* a, Mat* lu, const int* diag, bool reuse, int threads, bool split) {
    using Field=std::vector<Vec>;
    constexpr int nv=sizeof(Vec)/sizeof(double);

    Field b(n),x(n),v(n),p(n),t(n),ph(n),sh(n);
    scale_rows(n,ptr,col,raw,r,freegas,a,b.data(),diag,threads);
    // Eisenstat splitting: A = L D + U + E, with unit lower L.
    // Keep the off-diagonal corrections for ILU graph triangles (including wells).
    std::vector<Mat> diagonal(split?n:0), correction;
    std::vector<int> first(split?n+1:0), targets;
    if(!reuse){
        factor_blocks(n,ptr,col,diag,a,lu,split,diagonal,correction,first,targets);
    }
    auto apply=[&](const Field& f,Field &y){
        apply_blocks(n,ptr,col,diag,lu,f.data(),y.data());
    };
    auto mult=[&](const Field& f,Field &y){
        #pragma omp parallel for num_threads(threads) if(threads>1)
        for(int i=0;i<n;i++){
            Vec q{};
            for(int k=ptr[i];k<ptr[i+1];k++) q=q+a[k]*f[col[k]];
            y[i]=q;
        }
    };
    // Pack only fresh factors. Cached factors must keep row-major storage.
    if(split){
        for(int k=0;k<ptr[n];k++)lu[k]=lu[k].packed();
        for(int i=0;i<n;i++)diagonal[i]=(a[diag[i]]-diagonal[i]-diagonal[i]).packed();
    }
    Field upper(split?n:0);
    auto action=[&](const Field &f,Field& y,Field& z){
        if(!split){
            apply(f,y);
            mult(y,z);
            return;
        }
        // y = U^-1 f, z = L^-1 A y = D y + L^-1 (f + E y)
        for(int i=n-1;i>=0;i--){
            Vec q=f[i];
            for(int k=diag[i]+1;k<ptr[i+1];k++) q=q-lu[k].mul(y[col[k]]);
            upper[i]=q;
            y[i]=lu[diag[i]].mul(q);
        }
        for(int i=0;i<n;i++){
            Vec q=f[i]+diagonal[i].mul(y[i]);
            for(int k=first[i];k<first[i+1];k++) q=q+correction[k]*y[targets[k]];
            for(int k=ptr[i];k<diag[i];k++) q=q-lu[k].mul(z[col[k]]);
            z[i]=q;
        }
        for(int i=0;i<n;i++)z[i]=z[i]+upper[i];
    };
    Field shadow=b;
    if(split){
        for(int i=0;i<n;i++)
            for(int k=ptr[i];k<diag[i];k++)shadow[i]=shadow[i]-lu[k].mul(shadow[col[k]]);
    }
    Field residual=shadow;
    double rho=1,omega=1,alpha=1;
    const double limit=dot(b,b)*tol*tol;
    double threshold=limit;
    for(int it=0;it<(reuse?65:150);it++){
        if(dot(residual,residual)<=threshold){
            mult(x,t);
            for(int i=0;i<n;i++) t[i]=b[i]-t[i];
            if(!(dot(t,t)<=limit)){
                if(split && threshold>limit*1e-8){threshold*=.01;continue;}
                return -2;
            }
            for(int i=0;i<n;i++)out[i]=x[i].scaled(freegas[i]?1.:100.);
            return it;
        }
        double rho1=dot(shadow,residual);
        double beta=(rho1/rho)*(alpha/omega);
        rho=rho1;
        if(!std::isfinite(beta)) return -3;
        for(int i=0;i<n;i++)p[i]=residual[i]+(p[i]-v[i]*omega)*beta;
        action(p,ph,v);
        alpha=rho/dot(shadow,v);
        for(int i=0;i<n;i++){
            x[i]=x[i]+ph[i]*alpha;
            residual[i]=residual[i]-v[i]*alpha;
        }
        if(dot(residual,residual)<=threshold)continue;
        action(residual,sh,t);
        omega=dot(t,residual)/dot(t,t);
        for(int i=0;i<n;i++){
            x[i]=x[i]+sh[i]*omega;
            residual[i]=residual[i]-t[i]*omega;
        }
    }
    return -4;
}


API int solve_v2(int n,const int* ptr,const int* col,const double* raw,const void* r,
                 const uint8_t* flags,void* out,double tol,void* a,void* lu,
                 const int* diag,int reuse,int threads,int nv,int split){
    try{
        if(nv==2)return solve(n,ptr,col,raw,(const Vec2*)r,flags,(Vec2*)out,tol,
                              (Mat2*)a,(Mat2*)lu,diag,reuse!=0,threads,split!=0 && !reuse);
        return solve(n,ptr,col,raw,(const Vec*)r,flags,(Vec*)out,tol,
                     (Mat*)a,(Mat*)lu,diag,reuse!=0,threads,split!=0 && !reuse);
    }catch(...){return -5;}
}

// One pass over faces. Scatter analytic derivatives into precomputed CSR slots.
// For each phase the upstream cell follows the signed gravitational potential.
// The gas component carries free gas plus solution gas from upstream oil.
template<int N> static void flux(int ne,const int64_t* edges,const double* head,const double* tr,
    const double* pressure,const double* dpress,const double* rho,const double* drho,
    const double* mob,const double* dm,const double* rs,const double* drs,
    double* residual,double* values,const int* diag,const int* ij,const int* ji){
    for(int e=0;e<ne;e++){
        int i=int(edges[e]),j=int(edges[ne+e]);
        int oil=0;
        double oilflux=0,dl[3],du[3];
        for(int m=0;m<N;m++){
            int a=N*i+m,b=N*j+m;
            double pot=(pressure[a]-pressure[b])-head[e]*(rho[a]+rho[b]);
            bool left=pot>=0;
            double cond=tr[e]*mob[left?a:b], weight=tr[e]*pot;
            double flux=cond*pot;
            if(m==0){
                oil=left?i:j;
                oilflux=flux;
            }
            if(m==2) flux+=rs[oil]*oilflux;
            residual[a]+=flux;
            residual[b]-=flux;
            int ia=diag[N*a],ib=diag[N*b],ab=ij[N*N*e+N*m],ba=ji[N*N*e+N*m];
            for(int q=0;q<N;q++){
                int l=N*a+q,u=N*b+q;
                double x=cond*((-head[e]*drho[l]+(q==0))+dpress[l])+(left?weight*dm[l]:0.);
                double y=cond*((-head[e]*drho[u]-(q==0))-dpress[u])+(left?0.:weight*dm[u]);
                if(m==0){dl[q]=x;du[q]=y;}
                if(m==2){
                    x+=rs[oil]*dl[q]+(oil==i?oilflux*drs[3*i+q]:0.);
                    y+=rs[oil]*du[q]+(oil==j?oilflux*drs[3*j+q]:0.);
                }
                values[ia+q]+=x;
                values[ib+q]-=y;
                values[ab+q]=y;
                values[ba+q]=-x;
            }
        }
    }
}

API void faces_v2(int ne,const int64_t* edges,const double* head,const double* tr,
    const double* pressure,const double* dpress,const double* rho,const double* drho,
    const double* mob,const double* dm,const double* rs,const double* drs,
    double* residual,double* values,const int* diag,const int* ij,const int* ji,int nv){
    auto f=nv==2?flux<2>:flux<3>;
    f(ne,edges,head,tr,pressure,dpress,rho,drho,mob,dm,rs,drs,residual,values,diag,ij,ji);
}

// Regional Corey SCAL. Layout matches core/scal.py, cell/phase/primary.
API int scal_v1(int n,int nr,const int* id,const double* regions,const double* p,
                const double* sat,const double* ds,double* dk,double* kr,
                double* press,double* dp) {
    for (int i=0;i<n;++i) {
        if (id[i]<0 || id[i]>=nr) return 1;
        const double* r=regions+11*id[i];
        const double span=1.-(r[0]+r[1]+r[2]);
        for (int a=0;a<3;++a) {
            const int j=3*i+a;
            const double raw=(sat[j]-r[a==0 ? 1 : a==1 ? 0 : 2])/span;
            const double e=std::clamp(raw,0.,1.);
            const double slope=r[3+a]*r[6+a]*std::pow(e,r[6+a]-1.);
            kr[j]=r[3+a]*std::pow(e,r[6+a]);
            press[j]=p[i]+(a==1 ? -r[9]*(1.-e) : a==2 ? r[10]*e : 0.);
            for (int b=3*j;b<3*j+3;++b) {
                const double de=raw>=0 && raw<=1 ? ds[b]/span : 0.;
                dk[b]=slope*de;
                dp[b]=a ? r[8+a]*de : 0.;
            }
        }
    }
    return 0;
}
