// tools/gguf_list.cpp - minimal GGUF v3 tensor lister
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <fstream>
#include <vector>
static bool read_str(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l,8)) return false; s.resize(l);
    if (l && !f.read(&s[0], l)) return false; return true;
}
static bool skip_val(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t,4)) return false;
    static const int sz[13]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (t<=7 || t==10||t==11||t==12) { f.seekg(sz[t], std::ios::cur); return true; }
    if (t==8) { std::string s; return read_str(f,s); }
    if (t==9) { uint32_t at; uint64_t al; f.read((char*)&at,4); f.read((char*)&al,8);
        if (at==8){ for(uint64_t i=0;i<al;i++){std::string s; if(!read_str(f,s))return false;} return true;}
        int es = (at<=1)?1:(at<=3)?2:(at<=6)?4:8; f.seekg(es*al, std::ios::cur); return true; }
    return false;
}
int main(int argc, char** argv) {
    std::ifstream f(argv[1], std::ios::binary);
    char m[4]; f.read(m,4);
    if (memcmp(m,"GGUF",4)) { printf("not gguf\n"); return 1; }
    uint32_t ver; f.read((char*)&ver,4);
    uint64_t tc,kv; f.read((char*)&tc,8); f.read((char*)&kv,8);
    printf("version=%u tensors=%llu kv=%llu\n", ver,(unsigned long long)tc,(unsigned long long)kv);
    for (uint64_t i=0;i<kv;i++){ std::string k; if(!read_str(f,k))return 1; if(!skip_val(f))return 1; }
    const char* tnames[]={\"F32\",\"F16\",\"Q4_0\",\"Q4_1\",\"Q4_2\",\"Q4_3\",\"Q5_0\",\"Q5_1\",\"Q8_0\",\"Q8_1\",\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_K\"};
    for (uint64_t i=0;i<tc;i++){
        std::string name; if(!read_str(f,name))return 1;
        uint32_t nd; f.read((char*)&nd,4);
        uint64_t dims[4]={1,1,1,1};
        for(uint32_t d=0; d<nd; d++) f.read((char*)&dims[d],8);
        uint32_t tp; f.read((char*)&tp,4);
        uint64_t off; f.read((char*)&off,8);
        const char* tn = (tp<16)?tnames[tp]:"OTHER";
        uint64_t ne=dims[0];
        if(nd>1) ne*=dims[1]; if(nd>2) ne*=dims[2]; if(nd>3) ne*=dims[3];
        printf("%s nd=%u [", name.c_str(), nd);
        for(uint32_t d=0;d<nd;d++) printf("%llu%s",(unsigned long long)dims[d],d+1<nd?",":"");
        printf("] type=%s(%u) ne=%llu off=%llu\n", tn, tp, (unsigned long long)ne, (unsigned long long)off);
    }
    return 0;
}
