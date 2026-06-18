import numpy as np

def tv1d_denoise(y,lam):
    N=len(y)
    x=np.zeros(N)
    k=k0=0
    kplus=kminus=0
    umin=lam
    umax=-lam
    vmin=y[0]-lam
    vmax=y[0]+lam

    while True:
        while k==N-1:
            if umin<0:
                x[k0:kminus+1]=vmin
                k0=kminus+1

                if k0>=N:
                    return x

                k=kplus=kminus=k0
                vmin=y[k]
                vmax=y[k]+2*lam
                umin=lam
                umax=-lam

            elif umax>0:
                x[k0:kplus+1]=vmax
                k0=kplus+1

                if k0>=N:
                    return x

                k=kplus=kminus=k0
                vmin=y[k]-2*lam
                vmax=y[k]
                umin=lam
                umax=-lam

            else:
                v=vmin+umin/(k-k0+1)
                x[k0:N]=v
                return x

        k+=1

        umin+=y[k]-vmin
        umax+=y[k]-vmax

        if umin>=lam:
            vmin+=(umin-lam)/(k-k0+1)
            umin=lam
            kminus=k

        if umax<=-lam:
            vmax+=(umax+lam)/(k-k0+1)
            umax=-lam
            kplus=k

        if umin<0:
            x[k0:kminus+1]=vmin
            k0=kminus+1
            k=kplus=kminus=k0
            vmin=y[k]
            vmax=y[k]+2*lam
            umin=lam
            umax=-lam

        elif umax>0:
            x[k0:kplus+1]=vmax
            k0=kplus+1
            k=kplus=kminus=k0
            vmin=y[k]-2*lam
            vmax=y[k]
            umin=lam
            umax=-lam