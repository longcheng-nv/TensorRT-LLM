"""Tile the seven stress or eight normal conservation diagnostics over the same grid cells."""
SOURCE=r"""
template<bool NORMAL> __device__ void grid_diagnostics(
    int n,double volume,const double* centers,const double* xyz,
    const double* vector,const double* rho,const double* de,double* partials) {
    constexpr int C=NORMAL?8:7;
    __shared__ double warp_part[C][8];
    double acc[C]={0.};
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=256*gridDim.x){
        const double a=vector[3LL*i],b=vector[3LL*i+1],c=vector[3LL*i+2];
        const double x=NORMAL?a*volume:a,y=NORMAL?b*volume:b,z=NORMAL?c*volume:c;
        double rx=xyz[3LL*i]-centers[0],ry=xyz[3LL*i+1]-centers[1],rz=xyz[3LL*i+2]-centers[2];
        acc[0]+=x;acc[1]+=y;acc[2]+=z;
        acc[3]+=ry*z-rz*y;acc[4]+=rz*x-rx*z;acc[5]+=rx*y-ry*x;
        acc[6]+=de[i];
        if(NORMAL)acc[7]+=(a*a/rho[i]+b*b/rho[i])+c*c/rho[i];
    }
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int j=0;j<C;++j){
        #pragma unroll
        for(int d=16;d;d>>=1) acc[j]+=__shfl_down_sync(0xffffffff,acc[j],d);
        if(!lane)warp_part[j][warp]=acc[j];
    }
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int j=0;j<C;++j) {
            double v=lane<8?warp_part[j][lane]:0.;
            #pragma unroll
            for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
            const int channel=j<6?(NORMAL?j:6+j):(j==6?(NORMAL?12:15):14);
            if(!lane)partials[channel*gridDim.x+blockIdx.x]=v;
        }
    }
}
"""
