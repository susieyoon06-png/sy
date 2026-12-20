#include <mujoco/mujoco.h>
#include <SDL2/SDL.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <stdlib.h>

typedef struct {
    int manual, up, down, left, right;
} Input;

static void reset_course(const mjModel *m,mjData *d,unsigned seed){
    mj_resetData(m,d);
    if(seed){
        srand(seed);
        // Shuffle separated cells, then jitter each center within its cell.
        int cells[]={0,1,2,4,5,6,7,8};
        for(int i=0;i<m->nmocap;i++){
            int j=i+rand()%(8-i), cell=cells[j];
            cells[j]=cells[i];
            double *pos=d->mocap_pos+3*i;
            pos[0]=3.0*(cell%3-1)+.6*((double)rand()/RAND_MAX-.5);
            pos[1]=2.42*(cell/3-1)+.30*((double)rand()/RAND_MAX-.5);
        }
    }
    mj_forward(m,d);
}

static void arrow(Input *in,SDL_Scancode key,int pressed){
    switch(key){
        case SDL_SCANCODE_UP: in->up=pressed; break;
        case SDL_SCANCODE_DOWN: in->down=pressed; break;
        case SDL_SCANCODE_LEFT: in->left=pressed; break;
        case SDL_SCANCODE_RIGHT: in->right=pressed; break;
        default: return;
    }
    if(pressed) in->manual=1;
}

typedef struct {
    int turn, completed;
    double since, front, ray[5];
} Driver;

static void drive(mjData *d, Driver *a,Input in) {
    for(int i=0;i<5;i++){
        double r=d->sensordata[i];
        a->ray[i]=r<0 ? 4 : fmin(4,r);
    }
    double *r=a->ray;
    a->front=fmin(r[0],fmin(r[1],r[2]));
    if(in.manual){
        a->turn=0;
        double v=.85*(in.up-in.down), delta=.235*1.9*(in.left-in.right);
        d->ctrl[0]=(v-delta)/.12;
        d->ctrl[1]=(v+delta)/.12;
        return;
    }
    // Lock direction until the entire front clears.
    if(!a->turn && a->front<.85){
        a->turn=r[3]+r[1]>=r[4]+r[2]?1:-1;
        a->since=d->time;
    } else if(a->turn && d->time-a->since>.55 && a->front>1.18){
        a->turn=0;
        a->completed++;
    }
    double speed=a->turn?0:.78;
    double differential=.235*1.55*a->turn;
    d->ctrl[0]=(speed-differential)/.12;
    d->ctrl[1]=(speed+differential)/.12;
}

static int test(const mjModel *m,mjData *d){
    Input in={0};
    Driver a={0};
    double distance=0, resumed=0;
    int hits=0;
    for(int i=0;i<60000;i++){
        int previous=a.turn;
        drive(d,&a,in);
        if(previous!=a.turn && d->time<12)
            printf("%.2fs front %.2fm %s\n",d->time,a.front,a.turn>0?"LEFT":a.turn?"RIGHT":"FORWARD");
        double x=d->qpos[0],y=d->qpos[1];
        mj_step(m,d);
        double ds=hypot(x-d->qpos[0],y-d->qpos[1]);
        distance+=ds;
        if(a.completed==1 && !a.turn) resumed+=ds;
        for(int j=0;j<d->ncon;j++){
            const mjContact *c=d->contact+j;
            for(int k=0;k<2;k++){
                int g=c->geom[k];
                int body=m->geom_bodyid[g];
                if((body==0 && m->geom_type[g]!=mjGEOM_PLANE) || m->body_mocapid[body]>=0) hits++;
            }
        }
    }
    printf("%.1fs distance %.2fm, turns %d, contacts %d, first resumed travel %.2fm\n",
           d->time,distance,a.completed,hits,resumed);
    return !(hits==0 && distance>35 && resumed>.3 && a.completed>=5);
}

static int show(mjModel *m,mjData *d,unsigned seed){
    if(SDL_Init(SDL_INIT_VIDEO)) return fprintf(stderr,"%s\n",SDL_GetError());
    SDL_Window *w=SDL_CreateWindow("Scout | Autonomous UGV",SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,1100,800,SDL_WINDOW_OPENGL|SDL_WINDOW_RESIZABLE);
    SDL_GLContext gl=w?SDL_GL_CreateContext(w):NULL;
    if(!gl) return fprintf(stderr,"%s\n",SDL_GetError());
    SDL_StopTextInput();
    SDL_RaiseWindow(w);
    SDL_GL_SetSwapInterval(1);
    mjvCamera cam;
    mjvOption opt;
    mjvScene sc;
    mjrContext ctx;
    mjv_defaultCamera(&cam);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&sc);
    mjv_makeScene(m,&sc,500);
    mjr_defaultContext(&ctx);
    mjr_makeContext(m,&ctx,mjFONTSCALE_150);
    Input in={0};
    Driver a={0};
    int paused=0,follow=0,quit=0;
    Uint32 last=SDL_GetTicks();
    double pending=0;
    while(!quit){
        SDL_Event e;
        while(SDL_PollEvent(&e)){
            if(e.type==SDL_QUIT) quit=1;
            if(e.type==SDL_WINDOWEVENT && e.window.event==SDL_WINDOWEVENT_FOCUS_LOST)
                in=(Input){.manual=in.manual};
            if(e.type==SDL_KEYUP || (e.type==SDL_KEYDOWN && !e.key.repeat))
                arrow(&in,e.key.keysym.scancode,e.type==SDL_KEYDOWN);
            if(e.type!=SDL_KEYDOWN || e.key.repeat) continue;
            switch(e.key.keysym.scancode){
                default: break;
                case SDL_SCANCODE_ESCAPE: quit=1; break;
                case SDL_SCANCODE_SPACE: paused=!paused; break;
                case SDL_SCANCODE_C: follow=!follow; break;
                case SDL_SCANCODE_M: in=(Input){.manual=!in.manual}; break;
                case SDL_SCANCODE_N:
                case SDL_SCANCODE_R:
                    if(e.key.keysym.scancode==SDL_SCANCODE_N) seed=seed%999999+1;
                    reset_course(m,d,seed);
                    in=(Input){.manual=in.manual};
                    a=(Driver){0};
                    pending=0;
                    last=SDL_GetTicks();
                    break;
            }
        }
        Uint32 now=SDL_GetTicks();
        if(!paused) pending+=fmin(.1,(now-last)*.001);
        last=now;
        while(pending>=m->opt.timestep){
            drive(d,&a,in);
            mj_step(m,d);
            pending-=m->opt.timestep;
        }
        drive(d,&a,in);
        cam.azimuth=90;
        cam.elevation=follow?-48:-72;
        cam.distance=follow?4.5:12.8;
        for(int i=0;i<2;i++) cam.lookat[i]=follow?d->qpos[i]:0;
        mjv_updateScene(m,d,&opt,NULL,&cam,mjCAT_ALL,&sc);
        for(int i=0;i<5 && sc.ngeom<sc.maxgeom;i++){
            int site=m->sensor_objid[i];
            double *p=d->site_xpos+3*site, end[3];
            for(int k=0;k<3;k++) end[k]=p[k]+a.ray[i]*d->site_xmat[9*site+3*k+2];
            mjvGeom *g=sc.geoms+sc.ngeom++;
            float color[]={.12,1,.8,.8};
            if(a.ray[i]<.85){color[0]=1;color[1]=.16;color[2]=.08;}
            mjv_initGeom(g,mjGEOM_LINE,NULL,NULL,NULL,color);
            mjv_connector(g,mjGEOM_LINE,3,p,end);
        }
        mjrRect box={0};
        SDL_GL_GetDrawableSize(w,&box.width,&box.height);
        mjr_render(box,&sc,&ctx);
        char status[180];
        snprintf(status,sizeof status,"#%u   %s   %.1fs   %s   %s    Front %.2fm   L %.2fm   R %.2fm",
            seed,
            follow?"FOLLOW":"MAP",d->time,in.manual?"MANUAL":"AUTO",paused?"PAUSED":in.manual?(in.up?"FWD":in.down?"REV":in.left?"LEFT":in.right?"RIGHT":"STOP"):a.turn>0?"LEFT":a.turn?"RIGHT":"FORWARD",a.front,a.ray[3],a.ray[4]);
        mjr_overlay(mjFONT_SHADOW,mjGRID_TOPLEFT,box,status,NULL,&ctx);
        mjr_overlay(mjFONT_SHADOW,mjGRID_BOTTOMLEFT,box,"Arrows Drive   M Auto/Manual   N New   R Reset   C View   Space Pause   Esc Quit",NULL,&ctx);
        SDL_GL_SwapWindow(w);
        SDL_Delay(2);
    }
    mjr_freeContext(&ctx);
    mjv_freeScene(&sc);
    SDL_GL_DeleteContext(gl);
    SDL_DestroyWindow(w);
    SDL_Quit();
    return 0;
}

int main(int argc,char **argv){
    char error[1024];
    mjModel *m=mj_loadXML("arena.xml",NULL,error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    mjData *d=mj_makeData(m);
    int testing=argc>1 && !strcmp(argv[1],"--test");
    unsigned seed=testing?0:1+(unsigned)time(NULL)%999999;
    if(argc>2 && (testing || !strcmp(argv[1],"--seed"))) seed=strtoul(argv[2],NULL,10);
    if(m->nmocap!=5){fprintf(stderr,"Expected 5 obstacles\n");return 1;}
    reset_course(m,d,seed);
    int result=testing?test(m,d):show(m,d,seed);
    mj_deleteData(d);
    mj_deleteModel(m);
    return result;
}
