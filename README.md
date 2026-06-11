# Copy-Move Forgery Detection with ORB and RANSAC

Bu proje, Sayısal Görüntülerde Adli İnceleme Yöntemleri dersi kapsamında hazırlanmıştır. Projede copy-move görüntü sahteciliğinin tespiti için ORB tabanlı anahtar nokta çıkarımı, descriptor eşleştirme, RANSAC, kayma vektörü kümeleme ve morfolojik maske iyileştirme adımları kullanılmıştır.

## Proje Konusu

Copy-move sahteciliği, bir görüntü içerisindeki bölgenin kopyalanarak aynı görüntünün başka bir bölgesine yapıştırılmasıdır. Bu proje, bu tür sahtecilikleri CoMoFoD veri seti üzerinde tespit etmeyi amaçlamaktadır.

## Kullanılan Yöntemler

Projede iki farklı yöntem karşılaştırılmıştır:

1. Baseline ORB yöntemi
2. ORB + kayma vektörü kümeleme + RANSAC tabanlı önerilen yöntem

Önerilen yöntemin genel işlem adımları:


```text
Giriş görüntüsü → ORB → Eşleştirme → Vektör kümeleme → RANSAC → Maske → Morfolojik iyileştirme 

## Kullanılan Veri Seti