#include <android_native_app_glue.h>
#include <android/log.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <jni.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <utility>
#include <time.h>

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR,"Modela3D",__VA_ARGS__)
constexpr float PI=3.14159265358979323846f;
struct V3{float x,y,z;};
static V3 add(V3 a,V3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static V3 sub(V3 a,V3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static V3 mul(V3 a,float s){return {a.x*s,a.y*s,a.z*s};}
static float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V3 cross(V3 a,V3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V3 norm(V3 a){float l=std::sqrt(dot(a,a));return l>1e-6f?mul(a,1.f/l):V3{0,0,1};}
struct V4{float x,y,z,w;};
struct Mat{float m[16];};
static Mat identity(){Mat a{};a.m[0]=a.m[5]=a.m[10]=a.m[15]=1;return a;}
static Mat multiply(const Mat&a,const Mat&b){Mat o{};for(int c=0;c<4;c++)for(int r=0;r<4;r++)for(int k=0;k<4;k++)o.m[c*4+r]+=a.m[k*4+r]*b.m[c*4+k];return o;}
static Mat perspective(float fovy,float aspect,float nearp,float farp){Mat m{};float f=1.f/std::tan(fovy*.5f);m.m[0]=f/aspect;m.m[5]=f;m.m[10]=(farp+nearp)/(nearp-farp);m.m[11]=-1;m.m[14]=(2*farp*nearp)/(nearp-farp);return m;}
static Mat lookAt(V3 eye,V3 center,V3 up){V3 f=norm(sub(center,eye)),s=norm(cross(f,up)),u=cross(s,f);Mat m=identity();m.m[0]=s.x;m.m[1]=u.x;m.m[2]=-f.x;m.m[4]=s.y;m.m[5]=u.y;m.m[6]=-f.y;m.m[8]=s.z;m.m[9]=u.z;m.m[10]=-f.z;m.m[12]=-dot(s,eye);m.m[13]=-dot(u,eye);m.m[14]=dot(f,eye);return m;}
static Mat modelMatrix(V3 p,V3 r,V3 s){float cx=cosf(r.x),sx=sinf(r.x),cy=cosf(r.y),sy=sinf(r.y),cz=cosf(r.z),sz=sinf(r.z);Mat m=identity();
    // Rz * Ry * Rx * Scale
    m.m[0]=(cz*cy)*s.x;m.m[1]=(sz*cy)*s.x;m.m[2]=(-sy)*s.x;
    m.m[4]=(cz*sy*sx-sz*cx)*s.y;m.m[5]=(sz*sy*sx+cz*cx)*s.y;m.m[6]=(cy*sx)*s.y;
    m.m[8]=(cz*sy*cx+sz*sx)*s.z;m.m[9]=(sz*sy*cx-cz*sx)*s.z;m.m[10]=(cy*cx)*s.z;
    m.m[12]=p.x;m.m[13]=p.y;m.m[14]=p.z;return m;}
struct Vertex{float p[3],n[3];};
struct Mesh{GLuint vao=0,vbo=0;GLsizei count=0;};
struct Object{int kind=0;V3 pos{0,0,0},rot{0,0,0},scale{1,1,1};V4 color{.72f,.78f,.86f,1};Mesh mesh;};
struct App{android_app* app=nullptr;EGLDisplay display=EGL_NO_DISPLAY;EGLSurface surface=EGL_NO_SURFACE;EGLContext context=EGL_NO_CONTEXT;int width=1,height=1;GLuint meshProgram=0,uiProgram=0;GLint mvpLoc=-1,modelLoc=-1,colorLoc=-1,lightLoc=-1,cameraLoc=-1,uiColorLoc=-1;GLuint uiVao=0,uiVbo=0;std::vector<Object> objects;int selected=0,mode=0,tool=1;bool localSpace=true;float yaw=.65f,pitch=-.32f,dist=6.2f,pinchDistance=0;bool dragging=false,gizmoDrag=false,pinching=false;int axisDrag=-1;float lastX=0,lastY=0,touchStartX=0,touchStartY=0,lastGizmoX=0,lastGizmoY=0;bool tapCandidate=false;};
static void pushVertex(std::vector<Vertex>&v,V3 p,V3 n){v.push_back({{p.x,p.y,p.z},{n.x,n.y,n.z}});}
static void triangle(std::vector<Vertex>&v,V3 a,V3 b,V3 c){V3 n=norm(cross(sub(b,a),sub(c,a)));pushVertex(v,a,n);pushVertex(v,b,n);pushVertex(v,c,n);}
static void quad(std::vector<Vertex>&v,V3 a,V3 b,V3 c,V3 d){triangle(v,a,b,c);triangle(v,a,c,d);}
static Mesh uploadMesh(std::vector<Vertex>&v){Mesh m;glGenVertexArrays(1,&m.vao);glGenBuffers(1,&m.vbo);glBindVertexArray(m.vao);glBindBuffer(GL_ARRAY_BUFFER,m.vbo);glBufferData(GL_ARRAY_BUFFER,v.size()*sizeof(Vertex),v.data(),GL_STATIC_DRAW);glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),(void*)offsetof(Vertex,p));glEnableVertexAttribArray(1);glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),(void*)offsetof(Vertex,n));glBindVertexArray(0);m.count=(GLsizei)v.size();return m;}
static Mesh cubeMesh(){std::vector<Vertex>v;V3 a{-1,-1,-1},b{1,-1,-1},c{1,1,-1},d{-1,1,-1},e{-1,-1,1},f{1,-1,1},g{1,1,1},h{-1,1,1};quad(v,a,d,c,b);quad(v,e,f,g,h);quad(v,a,e,h,d);quad(v,b,c,g,f);quad(v,a,b,f,e);quad(v,d,h,g,c);return uploadMesh(v);}
static Mesh sphereMesh(){std::vector<Vertex>v;const int rings=18,sides=28;for(int r=0;r<rings;r++){float p0=PI*r/rings,p1=PI*(r+1)/rings;for(int s=0;s<sides;s++){float t0=2*PI*s/sides,t1=2*PI*(s+1)/sides;auto point=[](float p,float t){return V3{std::sin(p)*std::cos(t),std::cos(p),std::sin(p)*std::sin(t)};};V3 a=point(p0,t0),b=point(p0,t1),c=point(p1,t1),d=point(p1,t0);if(r>0)triangle(v,a,c,d);if(r<rings-1)triangle(v,a,b,c);}}return uploadMesh(v);}
static Mesh cylinderMesh(){std::vector<Vertex>v;const int sides=32;for(int i=0;i<sides;i++){float a=2*PI*i/sides,b=2*PI*(i+1)/sides;V3 p0{cosf(a),-1,sinf(a)},p1{cosf(b),-1,sinf(b)},p2{cosf(b),1,sinf(b)},p3{cosf(a),1,sinf(a)};triangle(v,p0,p1,p2);triangle(v,p0,p2,p3);triangle(v,{0,-1,0},p1,p0);triangle(v,{0,1,0},p3,p2);}return uploadMesh(v);}
static GLuint shader(GLenum type,const char*src){GLuint s=glCreateShader(type);glShaderSource(s,1,&src,nullptr);glCompileShader(s);GLint ok=0;glGetShaderiv(s,GL_COMPILE_STATUS,&ok);if(!ok){char log[1024];glGetShaderInfoLog(s,sizeof(log),nullptr,log);LOGE("shader: %s",log);}return s;}
static GLuint program(const char*vs,const char*fs){GLuint p=glCreateProgram();GLuint a=shader(GL_VERTEX_SHADER,vs),b=shader(GL_FRAGMENT_SHADER,fs);glAttachShader(p,a);glAttachShader(p,b);glBindAttribLocation(p,0,"aPos");glBindAttribLocation(p,1,"aNormal");glLinkProgram(p);glDeleteShader(a);glDeleteShader(b);GLint ok=0;glGetProgramiv(p,GL_LINK_STATUS,&ok);if(!ok){char log[1024];glGetProgramInfoLog(p,sizeof(log),nullptr,log);LOGE("link: %s",log);}return p;}
static const char* meshVS="#version 300 es\nprecision highp float;layout(location=0)in vec3 aPos;layout(location=1)in vec3 aNormal;uniform mat4 uMVP;uniform mat4 uModel;out vec3 vN;out vec3 vP;void main(){vec4 w=uModel*vec4(aPos,1.);vP=w.xyz;vN=mat3(transpose(inverse(uModel)))*aNormal;gl_Position=uMVP*vec4(aPos,1.);} ";
static const char* meshFS="#version 300 es\nprecision highp float;in vec3 vN;in vec3 vP;uniform vec4 uColor;uniform vec3 uLight;uniform vec3 uCamera;out vec4 outColor;void main(){vec3 N=normalize(vN);vec3 L=normalize(uLight-vP);vec3 V=normalize(uCamera-vP);vec3 H=normalize(L+V);float d=max(dot(N,L),0.);float spec=pow(max(dot(N,H),0.),48.);float rim=pow(1.-max(dot(N,V),0.),3.);vec3 base=uColor.rgb*(.18+.78*d);vec3 c=base+vec3(.34,.39,.46)*spec+vec3(.035,.075,.11)*rim;outColor=vec4(c,1.);} ";
static const char* uiVS="#version 300 es\nprecision highp float;layout(location=0)in vec2 aPos;layout(location=1)in vec4 aColor;out vec4 vColor;void main(){vColor=aColor;gl_Position=vec4(aPos,0.,1.);} ";
static const char* uiFS="#version 300 es\nprecision mediump float;in vec4 vColor;out vec4 outColor;void main(){outColor=vColor;} ";
static void initGL(App*a){const EGLint attribs[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_BLUE_SIZE,8,EGL_GREEN_SIZE,8,EGL_RED_SIZE,8,EGL_ALPHA_SIZE,8,EGL_DEPTH_SIZE,16,EGL_NONE};EGLint n;EGLConfig cfg; a->display=eglGetDisplay(EGL_DEFAULT_DISPLAY);eglInitialize(a->display,nullptr,nullptr);eglChooseConfig(a->display,attribs,&cfg,1,&n);EGLint fmt;eglGetConfigAttrib(a->display,cfg,EGL_NATIVE_VISUAL_ID,&fmt);ANativeWindow_setBuffersGeometry(a->app->window,0,0,fmt);const EGLint ca[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};a->context=eglCreateContext(a->display,cfg,EGL_NO_CONTEXT,ca);a->surface=eglCreateWindowSurface(a->display,cfg,a->app->window,nullptr);eglMakeCurrent(a->display,a->surface,a->surface,a->context);eglQuerySurface(a->display,a->surface,EGL_WIDTH,&a->width);eglQuerySurface(a->display,a->surface,EGL_HEIGHT,&a->height);a->meshProgram=program(meshVS,meshFS);a->mvpLoc=glGetUniformLocation(a->meshProgram,"uMVP");a->modelLoc=glGetUniformLocation(a->meshProgram,"uModel");a->colorLoc=glGetUniformLocation(a->meshProgram,"uColor");a->lightLoc=glGetUniformLocation(a->meshProgram,"uLight");a->cameraLoc=glGetUniformLocation(a->meshProgram,"uCamera");a->uiProgram=program(uiVS,uiFS);a->uiColorLoc=glGetUniformLocation(a->uiProgram,"uColor");glGenVertexArrays(1,&a->uiVao);glGenBuffers(1,&a->uiVbo);glEnable(GL_DEPTH_TEST);glEnable(GL_CULL_FACE);}
static void shutdownGL(App*a){if(a->display!=EGL_NO_DISPLAY){eglMakeCurrent(a->display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);if(a->context!=EGL_NO_CONTEXT)eglDestroyContext(a->display,a->context);if(a->surface!=EGL_NO_SURFACE)eglDestroySurface(a->display,a->surface);eglTerminate(a->display);}a->display=EGL_NO_DISPLAY;a->context=EGL_NO_CONTEXT;a->surface=EGL_NO_SURFACE;}
struct UIVertex{float p[2];float c[4];};static std::vector<UIVertex> uiVerts,textVerts;static std::vector<int> hierarchyRows;static void rect(float x,float y,float w,float h,V4 c){float x1=x,y1=y,x2=x+w,y2=y+h;auto add=[&](float px,float py){uiVerts.push_back({{px,py},{c.x,c.y,c.z,c.w}});};add(x1,y1);add(x2,y1);add(x2,y2);add(x1,y1);add(x2,y2);add(x1,y2);}
static std::vector<uint8_t> glyph(char ch){switch(ch){case 'A':return{14,17,17,31,17,17,17};case 'B':return{30,17,17,30,17,17,30};case 'C':return{14,17,16,16,16,17,14};case 'D':return{30,17,17,17,17,17,30};case 'E':return{31,16,16,30,16,16,31};case 'F':return{31,16,16,30,16,16,16};case 'G':return{14,17,16,23,17,17,15};case 'H':return{17,17,17,31,17,17,17};case 'I':return{31,4,4,4,4,4,31};case 'J':return{7,2,2,2,18,18,12};case 'K':return{17,18,20,24,20,18,17};case 'L':return{16,16,16,16,16,16,31};case 'M':return{17,27,21,21,17,17,17};case 'N':return{17,25,21,19,17,17,17};case 'O':return{14,17,17,17,17,17,14};case 'P':return{30,17,17,30,16,16,16};case 'Q':return{14,17,17,17,21,18,13};case 'R':return{30,17,17,30,20,18,17};case 'S':return{15,16,16,14,1,1,30};case 'T':return{31,4,4,4,4,4,4};case 'U':return{17,17,17,17,17,17,14};case 'V':return{17,17,17,17,17,10,4};case 'W':return{17,17,17,21,21,21,10};case 'X':return{17,17,10,4,10,17,17};case 'Y':return{17,17,10,4,4,4,4};case 'Z':return{31,1,2,4,8,16,31};case '0':return{14,17,19,21,25,17,14};case '1':return{4,12,4,4,4,4,14};case '2':return{14,17,1,2,4,8,31};case '3':return{30,1,1,14,1,1,30};case '4':return{2,6,10,18,31,2,2};case '5':return{31,16,16,30,1,1,30};case '6':return{14,16,16,30,17,17,14};case '7':return{31,1,2,4,8,8,8};case '8':return{14,17,17,14,17,17,14};case '9':return{14,17,17,15,1,1,14};case '+':return{0,4,4,31,4,4,0};case '-':return{0,0,0,31,0,0,0};case '/':return{1,2,2,4,8,8,16};case ':':return{0,4,4,0,4,4,0};case '.':return{0,0,0,0,0,12,12};case '[':return{14,8,8,8,8,8,14};case ']':return{14,2,2,2,2,2,14};default:return std::vector<uint8_t>(7,0);}}
static float sx(App*a){return a->width/1000.f;}static float sy(App*a){return a->height/440.f;}
static void uiRect(App*,float x,float y,float w,float h,V4 c){rect((x/1000.f)*2-1,1-(y/440.f)*2,(w/1000.f)*2,(h/440.f)*2,c);}
static void flushUI(App*a){if(uiVerts.empty())return;glUseProgram(a->uiProgram);glBindVertexArray(a->uiVao);glBindBuffer(GL_ARRAY_BUFFER,a->uiVbo);glBufferData(GL_ARRAY_BUFFER,uiVerts.size()*sizeof(UIVertex),uiVerts.data(),GL_DYNAMIC_DRAW);glEnableVertexAttribArray(0);glVertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,sizeof(UIVertex),(void*)offsetof(UIVertex,p));glEnableVertexAttribArray(1);glVertexAttribPointer(1,4,GL_FLOAT,GL_FALSE,sizeof(UIVertex),(void*)offsetof(UIVertex,c));glDrawArrays(GL_TRIANGLES,0,(GLsizei)uiVerts.size());uiVerts.clear();}
static void textRect(float x,float y,float w,float h,V4 c){float x1=(x/1000.f)*2-1,y1=1-(y/440.f)*2,w1=(w/1000.f)*2,h1=(h/440.f)*2;float x2=x1+w1,y2=y1-h1;auto add=[&](float px,float py){textVerts.push_back({{px,py},{c.x,c.y,c.z,c.w}});};add(x1,y1);add(x2,y1);add(x2,y2);add(x1,y1);add(x2,y2);add(x1,y2);}
static void drawText(App*a,float x,float y,const std::string&t,float scale,V4 c){float pixel=1.55f*scale;for(char ch:t){auto g=glyph(ch);for(int r=0;r<7;r++)for(int col=0;col<5;col++)if(g[r]&(1<<(4-col)))textRect(x+col*pixel,y+r*pixel,pixel*.88f,pixel*.88f,c);x+=6*pixel;}}
static void button(App*a,float x,float y,float w,float h,const std::string&label,bool active=false){uiRect(a,x,y,w,h,active?V4{.02f,.40f,.49f,1}:V4{.12f,.16f,.22f,1});float fs=1.1f;float textW=(float)label.size()*6.f*1.55f*fs;float tx=x+std::max(8.f,(w-textW)*.5f);drawText(a,tx,y+(h-10.f)/2,label,fs,active?V4{.92f,.99f,1,1}:V4{.82f,.88f,.96f,1});}
static V3 cameraEye(App*a){return {a->dist*cosf(a->pitch)*sinf(a->yaw),a->dist*sinf(a->pitch),a->dist*cosf(a->pitch)*cosf(a->yaw)};}
static void drawWorld(App*a){glViewport(0,0,a->width,a->height);glClearColor(.035f,.047f,.065f,1);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);float aspect=(float)a->width/a->height;Mat proj=perspective(48*PI/180,aspect,.1f,100);Mat view=lookAt(cameraEye(a),{0,0,0},{0,1,0});glUseProgram(a->meshProgram);glUniform3f(a->lightLoc,4,6,5);V3 eye=cameraEye(a);glUniform3f(a->cameraLoc,eye.x,eye.y,eye.z);
    for(Object&o:a->objects){Mat model=modelMatrix(o.pos,o.rot,o.scale),mvp=multiply(proj,multiply(view,model));glUniformMatrix4fv(a->modelLoc,1,GL_FALSE,model.m);glUniformMatrix4fv(a->mvpLoc,1,GL_FALSE,mvp.m);glUniform4f(a->colorLoc,o.color.x,o.color.y,o.color.z,o.color.w);glBindVertexArray(o.mesh.vao);glDrawArrays(GL_TRIANGLES,0,o.mesh.count);}glBindVertexArray(0);}
static bool project(App*a,V3 p,float&x,float&y){V3 eye=cameraEye(a),f=norm(sub(V3{0,0,0},eye)),s=norm(cross(f,{0,1,0})),u=cross(s,f),q=sub(p,eye);float z=dot(q,f);if(z<.15f)return false;float aspect=(float)a->width/a->height,scale=1.f/tanf(24*PI/180);float nx=dot(q,s)*scale/(z*aspect),ny=dot(q,u)*scale/z;x=(nx+1)*.5f*1000;y=(1-ny)*.5f*440;return true;}
static V3 rotatePoint(V3 p,V3 r){float cx=cosf(r.x),sx=sinf(r.x),cy=cosf(r.y),sy=sinf(r.y),cz=cosf(r.z),sz=sinf(r.z);V3 q{p.x,p.y*cx-p.z*sx,p.y*sx+p.z*cx};V3 z{q.x*cy+q.z*sy,q.y,-q.x*sy+q.z*cy};return {z.x*cz-z.y*sz,z.x*sz+z.y*cz,z.z};}
static float axisX[3],axisY[3],endX[3],endY[3];static void line2D(App*,float x1,float y1,float x2,float y2,float width,V4 color){float dx=x2-x1,dy=y2-y1,len=std::max(1.f,std::sqrt(dx*dx+dy*dy)),px=-dy/len*width/2,py=dx/len*width/2;auto P=[](float x,float y){return std::pair<float,float>{x/500.f-1,1-y/220.f};};auto add=[&](float x,float y){auto p=P(x,y);uiVerts.push_back({{p.first,p.second},{color.x,color.y,color.z,color.w}});};add(x1+px,y1+py);add(x2+px,y2+py);add(x2-px,y2-py);add(x1+px,y1+py);add(x2-px,y2-py);add(x1-px,y1-py);}
static void tri2D(App*,float x1,float y1,float x2,float y2,float x3,float y3,V4 c){auto p=[](float x,float y){return std::pair<float,float>{x/500.f-1,1-y/220.f};};auto a=p(x1,y1),b=p(x2,y2),d=p(x3,y3);for(auto q:{a,b,d})uiVerts.push_back({{q.first,q.second},{c.x,c.y,c.z,c.w}});}
static void tri2D(App*,float,float,float,float,float,float,V4);
static void drawGizmo(App*a){
    if(a->objects.empty())return;Object&o=a->objects[a->selected];float ox,oy;if(!project(a,o.pos,ox,oy))return;
    V3 local[3]={{1.35f,0,0},{0,1.35f,0},{0,0,1.35f}};V4 colors[3]={{1,.20f,.20f,1},{.20f,1,.38f,1},{.25f,.55f,1,1}};
    for(int i=0;i<3;i++){
        V3 gizRot=a->localSpace?o.rot:V3{0,0,0};V3 dir=rotatePoint(local[i],gizRot),ep=add(o.pos,dir);float ex,ey;if(!project(a,ep,ex,ey))continue;axisX[i]=ox;axisY[i]=oy;endX[i]=ex;endY[i]=ey;
        if(a->mode==1){
            float px=0,py=0,prevx=0,prevy=0;bool have=false;
            for(int j=0;j<=48;j++){float t=(float)j/48.f*2*PI;V3 q;if(i==0)q={0,1.18f*cosf(t),1.18f*sinf(t)};else if(i==1)q={1.18f*cosf(t),0,1.18f*sinf(t)};else q={1.18f*cosf(t),1.18f*sinf(t),0};q=add(o.pos,rotatePoint(q,a->localSpace?o.rot:V3{0,0,0}));if(project(a,q,px,py)){if(have)line2D(a,prevx,prevy,px,py,4,colors[i]);prevx=px;prevy=py;have=true;}else have=false;}
        }else{
            line2D(a,ox,oy,ex,ey,a->mode==2?7:6,colors[i]);
            float dx=ex-ox,dy=ey-oy,len=std::max(1.f,std::hypot(dx,dy)),ux=dx/len,uy=dy/len,px=-uy,py=ux;
            if(a->mode==0){float tipx=ex,tipy=ey,basex=ex-ux*17,basey=ey-uy*17;tri2D(a,tipx,tipy,basex+px*8,basey+py*8,basex-px*8,basey-py*8,colors[i]);}
            else {float cx=ex,cy=ey,r=7;uiRect(a,cx-r/2,cy-r/2,r,r,{.94f,.96f,1,1});uiRect(a,cx-r/2+2,cy-r/2+2,r-4,r-4,colors[i]);}
        }
        drawText(a,ex+7,ey-8,i==0?"X":i==1?"Y":"Z",1.25f,colors[i]);
    }
}
static const char* objectKindName(int kind){return kind==0?"CUBO":kind==1?"ESFERA":"CILINDRO";}
static void drawUI(App*a){
    uiVerts.clear();textVerts.clear();hierarchyRows.clear();glDisable(GL_DEPTH_TEST);glDisable(GL_CULL_FACE);glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    // Keep the 3D viewport visible; overlays float above the scene instead of painting over it.
    for(int gx=168;gx<832;gx+=42)uiRect(a,gx,48,1,327,{.24f,.33f,.43f,.12f});
    for(int gy=60;gy<376;gy+=42)uiRect(a,162,gy,674,1,{.24f,.33f,.43f,.12f});
    uiRect(a,0,0,1000,42,{.025f,.035f,.05f,.76f});
    drawText(a,15,13,"MODELA 3D",1.15f,{.28f,.88f,1,1});
    drawText(a,354,13,"OBJECT MODE",.95f,{.82f,.9f,.98f,1});button(a,483,5,98,31,"SELECT",a->tool==0);button(a,587,5,88,31,"LOCAL",a->localSpace);drawText(a,690,13,"JERARQUIA",.82f,{.82f,.9f,.98f,1});
    // Tool shelf on the left, with every action directly available.
    uiRect(a,6,48,156,322,{.035f,.05f,.07f,.78f});drawText(a,14,57,"HERRAMIENTAS",.75f,{.28f,.88f,1,1});
    const char* tools[]={"SELECCIONAR","MOVER","GIRAR","ESCALAR","+ CUBO","+ ESFERA","+ CILINDRO","GUARDAR","ELIMINAR"};int active=a->tool;
    for(int i=0;i<9;i++)button(a,11,78+i*32,146,29,tools[i],i==active);
    // Right inspector and object hierarchy remain visible without blocking the viewport.
    uiRect(a,836,48,158,322,{.035f,.05f,.07f,.78f});drawText(a,847,57,"INSPECTOR",.9f,{.28f,.88f,1,1});
    if(!a->objects.empty()){
        Object&o=a->objects[a->selected];drawText(a,847,82,objectKindName(o.kind),.85f,{.93f,.96f,1,1});
        drawText(a,847,102,a->mode==0?"POSICION":a->mode==1?"ROTACION":"ESCALA",.72f,{.72f,.82f,.92f,1});
        float vals[3]={a->mode==0?o.pos.x:a->mode==1?o.rot.x:o.scale.x,a->mode==0?o.pos.y:a->mode==1?o.rot.y:o.scale.y,a->mode==0?o.pos.z:a->mode==1?o.rot.z:o.scale.z};const char*axes[]={"X","Y","Z"};
        for(int i=0;i<3;i++){float y=125+i*48;drawText(a,847,y+9,axes[i],.9f,{.85f,.91f,.98f,1});button(a,868,y,30,28,"-");char v[20];std::snprintf(v,sizeof(v),"%.1f",vals[i]);drawText(a,905,y+9,v,.76f,{.84f,.9f,.98f,1});button(a,953,y,30,28,"+");}
        drawText(a,847,277,"JERARQUIA",.8f,{.28f,.88f,1,1});
        int first=std::max(0,std::min(a->selected-1,(int)a->objects.size()-3));for(int row=0;row<std::min(3,(int)a->objects.size());row++){int i=first+row;hierarchyRows.push_back(i);char label[22];std::snprintf(label,sizeof(label),"%02d %s",i+1,objectKindName(a->objects[i].kind));button(a,847,296+row*22,140,20,label,i==a->selected);}
    }
    // Lower tool shelf mirrors the reference editor's always-visible transform modes.
    uiRect(a,0,376,1000,64,{.025f,.035f,.05f,.82f});button(a,160,385,128,40,"MOVER",a->mode==0);button(a,296,385,128,40,"GIRAR",a->mode==1);button(a,432,385,128,40,"ESCALA",a->mode==2);button(a,650,385,138,40,"GUARDAR");button(a,800,385,180,40,"ELIMINAR");
    drawGizmo(a);uiVerts.insert(uiVerts.end(),textVerts.begin(),textVerts.end());flushUI(a);glDisable(GL_BLEND);glEnable(GL_DEPTH_TEST);glEnable(GL_CULL_FACE);
}
static void draw(App*a){if(a->display==EGL_NO_DISPLAY)return;drawWorld(a);drawUI(a);eglSwapBuffers(a->display,a->surface);}
static int hitButton(float x,float y){
    if(x>=483&&x<581&&y<42)return 0;if(x>=587&&x<675&&y<42)return 16;if(x>=681&&x<801&&y<42)return 17;
    if(x>=10&&x<158&&y>=78&&y<366){int i=int((y-78)/32);if(i>=0&&i<9)return i;}
    if(x>=858&&x<990&&y>=125&&y<269){int row=std::min(2,int((y-125)/48));if(x<900)return 20+row*2;if(x>=944)return 21+row*2;}
    if(x>=846&&x<990&&y>=296&&y<362)return 30+int((y-296)/22);
    if(y>=385&&y<425){if(x>=160&&x<288)return 1;if(x>=296&&x<424)return 2;if(x>=432&&x<560)return 3;if(x>=650&&x<788)return 7;if(x>=800&&x<980)return 8;}
    return -1;
}
static float distanceToSegment(float x,float y,int i);
static float gizmoDistance(App*a,float x,float y,int i){
    if(a->objects.empty())return 1e6f;if(a->mode!=1)return distanceToSegment(x,y,i);
    Object&o=a->objects[a->selected];float best=1e6f,px=0,py=0,qx=0,qy=0;bool have=false;
    for(int j=0;j<=48;j++){float t=(float)j/48.f*2*PI;V3 q;if(i==0)q={0,1.18f*cosf(t),1.18f*sinf(t)};else if(i==1)q={1.18f*cosf(t),0,1.18f*sinf(t)};else q={1.18f*cosf(t),1.18f*sinf(t),0};q=add(o.pos,rotatePoint(q,a->localSpace?o.rot:V3{0,0,0}));float nx,ny;if(project(a,q,nx,ny)){if(have){float dx=nx-qx,dy=ny-qy,den=dx*dx+dy*dy,u=den>0?std::clamp(((x-qx)*dx+(y-qy)*dy)/den,0.f,1.f):0.f;best=std::min(best,std::hypot(x-qx-u*dx,y-qy-u*dy));}qx=nx;qy=ny;have=true;}else have=false;}
    return best;
}
static void saveScene(App*a){const char*dir=a->app->activity->internalDataPath;std::string p=std::string(dir)+"/scene.dat";FILE*f=fopen(p.c_str(),"w");if(!f)return;fprintf(f,"%zu %d %d %f %f %f\n",a->objects.size(),a->selected,a->mode,a->yaw,a->pitch,a->dist);for(auto&o:a->objects)fprintf(f,"%d %f %f %f %f %f %f %f %f %f %f %f %f %f\n",o.kind,o.pos.x,o.pos.y,o.pos.z,o.rot.x,o.rot.y,o.rot.z,o.scale.x,o.scale.y,o.scale.z,o.color.x,o.color.y,o.color.z,o.color.w);fclose(f);}
static void loadScene(App*a){
    const char*dir=a->app->activity->internalDataPath;std::string p=std::string(dir)+"/scene.dat";FILE*f=fopen(p.c_str(),"r");if(!f)return;
    size_t count=0;int sel=0,mode=0;if(fscanf(f,"%zu %d %d %f %f %f",&count,&sel,&mode,&a->yaw,&a->pitch,&a->dist)!=6){fclose(f);return;}
    char line[2048];fgets(line,sizeof(line),f);std::vector<Object>loaded;
    for(size_t i=0;i<count&&i<100;i++){
        if(!fgets(line,sizeof(line),f))break;Object o;
        int n=sscanf(line,"%d %f %f %f %f %f %f %f %f %f %f %f %f %f",&o.kind,&o.pos.x,&o.pos.y,&o.pos.z,&o.rot.x,&o.rot.y,&o.rot.z,&o.scale.x,&o.scale.y,&o.scale.z,&o.color.x,&o.color.y,&o.color.z,&o.color.w);
        if(n<13)continue;if(n==13)o.color.w=1.f;
        o.mesh=o.kind==0?cubeMesh():o.kind==1?sphereMesh():cylinderMesh();loaded.push_back(o);
    }
    fclose(f);if(loaded.empty())return;
    // Migrate close-spaced objects created by the old 0.2 editor, which offset each new mesh by only 0.18 units.
    bool migrated=false;
    for(size_t i=1;i<loaded.size();i++){
        bool overlap=false;for(size_t j=0;j<i;j++){V3 d=sub(loaded[i].pos,loaded[j].pos);if(dot(d,d)<.36f){overlap=true;break;}}
        if(!overlap)continue;V3 original=loaded[i].pos;const float offsets[]={2.2f,-2.2f,4.4f,-4.4f,6.6f,-6.6f,8.8f,-8.8f};
        for(float off:offsets){V3 candidate=original;candidate.x+=off;bool clear=true;for(size_t j=0;j<i;j++){V3 d=sub(candidate,loaded[j].pos);if(dot(d,d)<3.24f){clear=false;break;}}if(clear){loaded[i].pos=candidate;migrated=true;break;}}
    }
    if(a->dist<7.0f)a->dist=8.2f;a->objects=std::move(loaded);a->selected=std::clamp(sel,0,int(a->objects.size())-1);a->mode=std::clamp(mode,0,2);a->tool=a->mode+1;if(migrated)saveScene(a);
}
static void addObject(App*a,int kind){Object o;o.kind=kind;o.mesh=kind==0?cubeMesh():kind==1?sphereMesh():cylinderMesh();static V4 colors[]={{.72f,.78f,.86f,1},{.96f,.52f,.25f,1},{.38f,.78f,.58f,1},{.68f,.48f,.92f,1},{.95f,.78f,.30f,1}};o.color=colors[a->objects.size()%5];if(!a->objects.empty())o.pos=a->objects[a->selected].pos;o.pos.x+=(a->objects.size()%2?2.1f:-2.1f);a->objects.push_back(o);a->selected=int(a->objects.size())-1;}
static float distanceToSegment(float x,float y,int i){float dx=endX[i]-axisX[i],dy=endY[i]-axisY[i],den=dx*dx+dy*dy,t=den>0?std::clamp(((x-axisX[i])*dx+(y-axisY[i])*dy)/den,0.f,1.f):0.f;return std::hypot(x-axisX[i]-t*dx,y-axisY[i]-t*dy);}
static int32_t input(android_app*app,AInputEvent*event){
    App*a=(App*)app->userData;if(AInputEvent_getType(event)!=AINPUT_EVENT_TYPE_MOTION)return 0;
    int act=AMotionEvent_getAction(event),masked=act&AMOTION_EVENT_ACTION_MASK,count=AMotionEvent_getPointerCount(event);
    auto xy=[&](int i,float&x,float&y){x=AMotionEvent_getX(event,i)/a->width*1000.f;y=AMotionEvent_getY(event,i)/a->height*440.f;};
    if(masked==AMOTION_EVENT_ACTION_DOWN){float x,y;xy(0,x,y);int b=hitButton(x,y);if(b>=0){
        if(b==0){a->tool=0;a->axisDrag=-1;}else if(b==1){a->mode=0;a->tool=1;}else if(b==2){a->mode=1;a->tool=2;}else if(b==3){a->mode=2;a->tool=3;}
        else if(b==4)addObject(a,0);else if(b==5)addObject(a,1);else if(b==6)addObject(a,2);
        else if(b==16)a->localSpace=!a->localSpace;else if(b==17&&!a->objects.empty())a->selected=(a->selected+1)%a->objects.size();else if(b==7)saveScene(a);else if(b==8){if(a->objects.size()>1){a->objects.erase(a->objects.begin()+a->selected);a->selected=std::clamp(a->selected,0,int(a->objects.size())-1);}}
        else if(b>=30&&!a->objects.empty()){int row=b-30;if(row<(int)hierarchyRows.size())a->selected=hierarchyRows[row];}
        else if(b>=20&&b<26&&!a->objects.empty()){int axis=(b-20)/2,dir=((b-20)%2==0)?-1:1;Object&o=a->objects[a->selected];if(a->mode==0){float*p=axis==0?&o.pos.x:axis==1?&o.pos.y:&o.pos.z;*p+=dir*.25f;}else if(a->mode==1){float*p=axis==0?&o.rot.x:axis==1?&o.rot.y:&o.rot.z;*p+=dir*PI/12;}else{float*p=axis==0?&o.scale.x:axis==1?&o.scale.y:&o.scale.z;*p=std::clamp(*p*(dir>0?1.15f:.87f),.15f,4.f);}}
        return 1;}
        if(x>162&&x<836&&y>45&&y<375){a->touchStartX=x;a->touchStartY=y;a->tapCandidate=true;float best=100;for(int i=0;i<3;i++){float d=gizmoDistance(a,x,y,i);if(d<best){best=d;a->axisDrag=i;}}if(best<48){a->gizmoDrag=true;}else{a->dragging=true;a->axisDrag=-1;}a->lastX=x;a->lastY=y;return 1;}return 0;
    }
    if(masked==AMOTION_EVENT_ACTION_POINTER_DOWN&&count>=2){float x0,y0,x1,y1;xy(0,x0,y0);xy(1,x1,y1);if(x0<162||x0>836||x1<162||x1>836||y0<45||y0>375||y1<45||y1>375)return 0;a->pinchDistance=std::hypot(x1-x0,y1-y0);a->pinching=true;a->tapCandidate=false;a->dragging=false;a->gizmoDrag=false;return 1;}
    if(masked==AMOTION_EVENT_ACTION_MOVE){
        if(count>=2&&!a->gizmoDrag){float x0,y0,x1,y1;xy(0,x0,y0);xy(1,x1,y1);float d=std::hypot(x1-x0,y1-y0);if(a->pinchDistance>1&&d>1)a->dist=std::clamp(a->dist*a->pinchDistance/d,2.2f,22.f);a->pinchDistance=d;a->pinching=true;return 1;}
        if(a->pinching)return 1;float x,y;xy(0,x,y);float dx=x-a->lastX,dy=y-a->lastY;if(std::hypot(x-a->touchStartX,y-a->touchStartY)>8)a->tapCandidate=false;
        if(a->gizmoDrag&&a->axisDrag>=0){int ax=a->axisDrag;float vx=endX[ax]-axisX[ax],vy=endY[ax]-axisY[ax],len=std::max(1.f,std::hypot(vx,vy)),d=(dx*vx+dy*vy)/len*.012f;Object&o=a->objects[a->selected];if(a->mode==0){float*p=ax==0?&o.pos.x:ax==1?&o.pos.y:&o.pos.z;*p+=d;}else if(a->mode==1){float ox=axisX[ax],oy=axisY[ax],rx=a->lastX-ox,ry=a->lastY-oy,rr=std::max(100.f,rx*rx+ry*ry);float delta=(rx*dy-ry*dx)/rr*2.4f;float*p=ax==0?&o.rot.x:ax==1?&o.rot.y:&o.rot.z;*p+=delta;}else{float*p=ax==0?&o.scale.x:ax==1?&o.scale.y:&o.scale.z;*p=std::clamp(*p+d*.45f,.15f,4.f);}}
        else if(a->dragging){a->yaw-=dx*.009f;a->pitch=std::clamp(a->pitch+dy*.007f,-1.2f,.65f);}a->lastX=x;a->lastY=y;return 1;
    }
    if(masked==AMOTION_EVENT_ACTION_POINTER_UP){a->pinchDistance=0;a->pinching=false;a->dragging=false;return 1;}
    if(masked==AMOTION_EVENT_ACTION_UP||masked==AMOTION_EVENT_ACTION_CANCEL){if(masked==AMOTION_EVENT_ACTION_UP&&a->tapCandidate&&!a->objects.empty()){float tx,ty;xy(0,tx,ty);int bestIndex=-1;float best=70.f;for(int i=0;i<(int)a->objects.size();i++){float px,py;if(project(a,a->objects[i].pos,px,py)){float d=std::hypot(tx-px,ty-py);if(d<best){best=d;bestIndex=i;}}}if(bestIndex>=0)a->selected=bestIndex;}a->tapCandidate=false;a->dragging=false;a->gizmoDrag=false;a->pinching=false;a->pinchDistance=0;a->axisDrag=-1;return 1;}
    return 0;
}
static void command(android_app*app,int32_t cmd){App*a=(App*)app->userData;switch(cmd){case APP_CMD_INIT_WINDOW:if(app->window){initGL(a);if(a->objects.empty()){addObject(a,0);loadScene(a);}else{for(auto&o:a->objects)o.mesh=o.kind==0?cubeMesh():o.kind==1?sphereMesh():cylinderMesh();}draw(a);}break;case APP_CMD_TERM_WINDOW:shutdownGL(a);break;case APP_CMD_WINDOW_RESIZED:if(a->display!=EGL_NO_DISPLAY){eglQuerySurface(a->display,a->surface,EGL_WIDTH,&a->width);eglQuerySurface(a->display,a->surface,EGL_HEIGHT,&a->height);}break;case APP_CMD_SAVE_STATE:saveScene(a);break;}}
void android_main(android_app*app){app_dummy();App a;a.app=app;app->userData=&a;app->onAppCmd=command;app->onInputEvent=input;while(true){int events=0;android_poll_source*source=nullptr;int ident=ALooper_pollOnce(0,nullptr,&events,(void**)&source);if(ident>=0&&source)source->process(app,source);if(app->destroyRequested){shutdownGL(&a);return;}if(a.display!=EGL_NO_DISPLAY)draw(&a);timespec frame{0,16666667};nanosleep(&frame,nullptr);}}
