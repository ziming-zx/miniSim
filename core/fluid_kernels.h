// Monotone input tables use the right slope at knots, including end extrapolation.
struct Curve { double value, slope; };
static int segment(const double* table,int rows,int stride,double x){
    int lo=0,hi=rows-1;
    while(hi-lo>1){
        int mid=(hi+lo)/2;
        if(table[stride*mid]<=x) lo=mid; else hi=mid;
    }
    return lo;
}
static Curve curve(const double* table,int rows,int stride,int col,double x,bool reciprocal=false){
    const double *r=table+stride*segment(table,rows,stride,x);
    double a=r[col],b=r[stride+col];
    if(reciprocal){a=1/a;b=1/b;}
    double d=(b-a)/(r[stride]-r[0]);
    return {a+d*(x-r[0]),d};
}

// Input oil table contains Rs, Pb, Bo and viscosity. Optional branches are
// increments vs. pressure above Pb. Only the two bracketing curves are evaluated.
API int pvt(int n,int no,int ng,int nb,const double* oil,const double* gas,
            const double* br,const int* off,const double* inc,const double* cfg,
            const double* p,const double* u,const uint8_t* freegas,
            double* rs,double* drs,double* pb,double* dpb,double* b,double* db,
            double* mu,double* dm,double* rho,double* drho,int threads){
    const bool linear=cfg[9]!=0;
    int valid=1;
    #pragma omp parallel for num_threads(threads) if(threads>1) reduction(&:valid)
    for(int i=0;i<n;i++){
        const int a=i*3,h=a*3,k=freegas[i]?0:2;
        double x=p[i];
        Curve sat=curve(oil+1,no,4,-1,x);
        rs[i]=freegas[i]?sat.value:u[i];
        drs[a+k]=freegas[i]?sat.slope:1.;
        Curve bubble=curve(oil,no,4,1,rs[i]);
        pb[i]=bubble.value;
        dpb[a+k]=bubble.slope*drs[a+k];
        double excess=x-pb[i];
        for(int j=0;j<2;j++){
            Curve f=curve(oil+1,no,4,1+j,pb[i]);
            const double c=j?cfg[5]:-cfg[4];
            const double factor=linear?(j?1.:1.+c*excess):std::exp(c*excess);
            double v=f.value*factor+(linear && j?cfg[6]*excess:0.);
            double slope=linear?(j?cfg[6]:f.value*c):c*v;
            double satSlope=f.slope*factor;
            double extra=0.;
            if(nb){
                int l=segment(br,nb,1,rs[i]);
                double inv=1/(br[l+1]-br[l]),w=(rs[i]-br[l])*inv;
                Curve left=curve(inc+3*off[l],off[l+1]-off[l],3,1+j,excess);
                Curve right=curve(inc+3*off[l+1],off[l+2]-off[l+1],3,1+j,excess);
                v+=left.value+w*(right.value-left.value);
                slope+=(1-w)*left.slope+w*right.slope;
                extra=(right.value-left.value)*inv;
            }
            (j?mu:b)[a]=v;
            double *dv=(j?dm:db)+h;
            dv[0]=slope;
            dv[k]=satSlope*dpb[a+k]+slope*((k==0)-dpb[a+k])+extra*drs[a+k];
        }
        b[a+1]=cfg[1]*(linear?1-cfg[2]*(x-cfg[0]):std::exp(-cfg[2]*(x-cfg[0])));
        db[h+3]=-cfg[2]*(linear?cfg[1]:b[a+1]);
        mu[a+1]=cfg[3];
        Curve bg=curve(gas,ng,3,1,x,linear),mg=curve(gas,ng,3,2,x);
        b[a+2]=linear?1/bg.value:bg.value;
        db[h+6]=linear?-bg.slope/(bg.value*bg.value):bg.slope;
        mu[a+2]=mg.value;
        dm[h+6]=mg.slope;
        for(int m=0;m<3;m++){
            int t=a+m;
            if(!(b[t]>0 && mu[t]>0))valid=0;
            rho[t]=cfg[10+m]/b[t];
            if(m==0) rho[t]+=rs[i]*cfg[12]/b[t];
            for(int q=0;q<3;q++)
                drho[3*t+q]=-(rho[t]/b[t])*db[3*t+q];
        }
        drho[h+k]+=(cfg[12]/b[a])*drs[a+k];
    }
    return valid;
}

// Fixed-point hydrostatic gradient for an ordered string of perforations.
// Freeze this gradient during a nonlinear step. Production only, no backflow.
API void segment_head(int n,double target,double g,const double* depth,const double* p,
                      const double* coef,const double* rho,double* head,double* scratch){
    double *weight=scratch,*local=weight+n,*eff=local+n,*mixed=eff+n;
    head[0]=0;
    for(int i=0;i<n;i++){
        weight[i]=0;
        double mass=0;
        for(int j=3*i;j<3*i+3;j++){
            weight[i]+=coef[j];
            mass+=coef[j]*rho[j];
        }
        local[i]=mass/std::max(weight[i],1.e-20);
        if(i)head[i]=head[i-1]+g*(depth[i]-depth[i-1])*local[i];
    }
    for(int it=0;it<30;it++){
        for(int i=0;i<n;i++)eff[i]=p[i]-head[i];
        double bhp=-INFINITY;
        for(int pass=0;pass<n;pass++){
            double sum=0,w=0;
            for(int i=0;i<n;i++)if(eff[i]>=bhp){
                sum+=weight[i]*eff[i];
                w+=weight[i];
            }
            double next=(sum-target)/std::max(w,1.e-20);
            if(next<=bhp)break;
            bhp=next;
        }
        double stream[3]={};
        for(int i=n-1;i>=0;i--){
            double flow=0,mass=0;
            for(int m=0;m<3;m++){
                stream[m]+=coef[3*i+m]*std::max(eff[i]-bhp,0.);
                mass+=rho[3*i+m]*stream[m];
                flow+=stream[m];
            }
            mixed[i]=flow>1.e-14?mass/flow:local[i];
        }
        double top=0,err=0;
        for(int i=1;i<n;i++){
            top+=g*(depth[i]-depth[i-1])*mixed[i];
            double d=top-head[i];
            head[i]+=.35*d;
            err=std::max(err,std::abs(d));
        }
        if(err<1.)break;
    }
}

// Oil carrier contribution and derivatives are accumulated after phase volumes.
API void stock3(int n,double cr,double pref,const double* pv,const double* p,
                const double* sat,const double* ds,const double* b,const double* db,
                const double* rs,const double* drs,double* stock,double* jac){
    for(int i=0;i<n;i++){
        double volume=pv[i]*(1.+cr*(p[i]-pref));
        for(int a=i*3;a<i*3+3;a++){
            double v=volume/b[a],f=sat[a]/b[a];
            stock[a]=v*sat[a];
            for(int q=a*3;q<a*3+3;q++)jac[q]=v*(ds[q]-f*db[q]);
            jac[3*a]+=cr*pv[i]*sat[a]/b[a];
        }
        stock[3*i+2]+=rs[i]*stock[3*i];
        for(int m=0;m<3;m++)jac[9*i+6+m]+=rs[i]*jac[9*i+m]+stock[3*i]*drs[3*i+m];
    }
}

API void mobility(int n,const double* kr,const double* dk,const double* b,const double* db,
                  const double* mu,const double* dmu,double* mob,double* dm){
    for(int i=0;i<n*3;i++){
        double d=mu[i]*b[i];
        mob[i]=kr[i]/d;
        for(int k=i*3;k<i*3+3;k++)
            dm[k]=dk[k]/d-mob[i]*(db[k]/b[i]+dmu[k]/mu[i]);
    }
}
