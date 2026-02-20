#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// ==========================================
// BOLUM 1: Veri Yapilari ve Tanimlamalar
// ==========================================

// Desteklenen veri tipleri
typedef enum {
    DTYPE_FLOAT32, // Standart 32-bit float
    DTYPE_FLOAT16, // 16-bit float 
    DTYPE_INT8     // Quantized 8-bit integer
} TensorDtype;

// Dinamik Tensor Yapisi
typedef struct {
    void* data;          // Veriyi tutan ham bellek isaretcisi
    size_t size;         // Toplam eleman sayisi
    uint8_t* shape;      // Boyut bilgisi 
    uint8_t shape_len;   // Boyut dizisinin uzunlugu 
    TensorDtype dtype;   // Veri tipi etiketi
} Tensor;

// Fonksiyon Prototipleri
Tensor* create_tensor(size_t size, uint8_t* shape, uint8_t shape_len, TensorDtype dtype);
void free_tensor(Tensor* t);
void print_tensor_summary(Tensor* t);
void print_tensor_data(Tensor* t);
void tensor_relu_float32(Tensor* t);
Tensor* quantize_tensor(Tensor* input, float scale, int8_t zero_point);

// ==========================================
// BOLUM 2: Fonksiyon Implementasyonlari
// ==========================================

// Tensor olusturma ve bellek ayirma
Tensor* create_tensor(size_t size, uint8_t* shape, uint8_t shape_len, TensorDtype dtype) {
    // Dongu degiskeni en basta tanimlanmali (Eski C derleyicileri icin duzeltme)
    int i;
    size_t element_size = 0;
    
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    if (!t) return NULL;

    t->size = size;
    t->shape_len = shape_len;
    t->dtype = dtype;

    // Sekil bilgisini kopyala
    t->shape = (uint8_t*)malloc(shape_len * sizeof(uint8_t));
    
    for(i = 0; i < shape_len; i++) {
        t->shape[i] = shape[i];
    }

    // Veri tipi boyutuna gore bellek ayir
    switch (dtype) {
        case DTYPE_FLOAT32: element_size = sizeof(float); break;
        case DTYPE_FLOAT16: element_size = sizeof(uint16_t); break; // FP16 simulasyonu
        case DTYPE_INT8:    element_size = sizeof(int8_t); break;
    }

    t->data = malloc(size * element_size);
    
    if (t->data == NULL) {
        printf("[Hata] Bellek yetersiz!\n");
        free(t->shape);
        free(t);
        return NULL;
    }
    
    return t;
}

// Bellegi temizle
void free_tensor(Tensor* t) {
    if (t) {
        if (t->data) free(t->data);
        if (t->shape) free(t->shape);
        free(t);
    }
}

// Float32 -> Int8 Quantization Islemi (Model Kucultme)
Tensor* quantize_tensor(Tensor* input, float scale, int8_t zero_point) {
    size_t i; // Degiskeni disari aldik
    float* src;
    int8_t* dst;
    Tensor* q_tensor;

    if (input->dtype != DTYPE_FLOAT32) {
        printf("Hata: Sadece Float32 tensorler quantize edilebilir!\n");
        return NULL;
    }

    // Yeni Int8 tensor olustur
    q_tensor = create_tensor(input->size, input->shape, input->shape_len, DTYPE_INT8);
    
    src = (float*)input->data;
    dst = (int8_t*)q_tensor->data;

    for (i = 0; i < input->size; i++) {
        // Quantization formulu: q = (real / scale) + zero_point
        // round() fonksiyonu en yakin tamsayiya yuvarlar
        float val = round(src[i] / scale) + zero_point;
        
        // Clipping (-128 ile 127 arasina sikistirma)
        if (val > 127) val = 127;
        if (val < -128) val = -128;
        
        dst[i] = (int8_t)val;
    }

    return q_tensor;
}

// ReLU Aktivasyon Fonksiyonu (Sadece Float32)
void tensor_relu_float32(Tensor* t) {
    size_t i; // Degiskeni disari aldik
    float* data;

    if (t->dtype != DTYPE_FLOAT32) return;
    
    data = (float*)t->data;
    for(i = 0; i < t->size; i++) {
        if(data[i] < 0) data[i] = 0.0f; // Negatifleri sifirla
    }
}

// Tensor ozetini yazdir
void print_tensor_summary(Tensor* t) {
    size_t total_bytes = 0;

    printf("--- Tensor Ozet ---\n");
    printf("Boyut (Rank): %d\n", t->shape_len);
    printf("Eleman Sayisi: %zu\n", t->size);
    
    printf("Veri Tipi: ");
    switch(t->dtype) {
        case DTYPE_FLOAT32: 
            printf("Float32 (32-bit)\n"); 
            total_bytes = t->size * sizeof(float);
            break;
        case DTYPE_INT8:    
            printf("Int8 (Quantized 8-bit)\n"); 
            total_bytes = t->size * sizeof(int8_t);
            break;
        default: 
            printf("Diger\n"); 
            break;
    }
    printf("Bellek Kullanimi: %zu Byte\n", total_bytes);
    printf("-------------------\n");
}

// Tensor verisini yazdir
void print_tensor_data(Tensor* t) {
    size_t i; // Degiskeni disari aldik
    
    printf("Veri: [ ");
    for (i = 0; i < t->size; i++) {
        if (t->dtype == DTYPE_FLOAT32) {
            printf("%.4f ", ((float*)t->data)[i]);
        } else if (t->dtype == DTYPE_INT8) {
            printf("%d ", ((int8_t*)t->data)[i]);
        }
    }
    printf("]\n\n");
}

// ==========================================
// BOLUM 3: Ana Uygulama
// ==========================================

int main() {
    // Degisken tanimlamalari
    uint8_t shape[] = {4};
    Tensor* sensor_data;
    Tensor* quantized_output;
    float* raw_ptr;

    printf("\n=== TinyML Gomulu Tensor Yonetim Sistemi ===\n");
    printf("Senaryo: Bellek kisitli bir mikrodenetleyicide \n");
    printf("Yapay Zeka modelinin boyutunu dusurme.\n\n");

    // 1. Senaryo: Sensorden ham veri okundugunu varsayalim (Float32)
    sensor_data = create_tensor(4, shape, 1, DTYPE_FLOAT32);
    
    // Veriyi doldur
    if (sensor_data) {
        raw_ptr = (float*)sensor_data->data;
        raw_ptr[0] = 1.5f;
        raw_ptr[1] = -2.0f;
        raw_ptr[2] = 3.1f;
        raw_ptr[3] = -0.5f;
    }

    printf("ADIM 1: Ham Sensor Verisi (Float32)\n");
    print_tensor_summary(sensor_data);
    print_tensor_data(sensor_data);

    // 2. Senaryo: Aktivasyon Fonksiyonu uygula
    printf("ADIM 2: ReLU Aktivasyonu Uygulaniyor (Negatifler -> 0)...\n");
    tensor_relu_float32(sensor_data);
    print_tensor_data(sensor_data);

    // 3. Senaryo: Quantization
    printf("ADIM 3: Quantization (Float32 -> Int8)\n");
    printf(">> Bu islem bellek kullanimini 4 kat dusurecek (32-bit -> 8-bit).\n");
    
    quantized_output = quantize_tensor(sensor_data, 0.1f, 0);
    
    if (quantized_output) {
        print_tensor_summary(quantized_output);
        print_tensor_data(quantized_output);
    }

    // Temizlik
    free_tensor(sensor_data);
    free_tensor(quantized_output);

    printf("Islem tamamlandi. Bellek optimizasyonu basarili.\n");
    
    // Pencerenin hemen kapanmamasi icin
    getchar(); 
    
    return 0;
}
