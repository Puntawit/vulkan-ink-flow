# D2 · Vulkan Ink Flow ที่กริด 64×64

## RenderDoc captures

- [Jacobi · เฟรม 31](Jacobi-64_capture.rdc)
- [Walk-on-boundary · เฟรม 31](WalkOnBoundary-64_capture.rdc)

ทั้งคู่รัน Jacobi 640 รอบใน 30 เฟรมแรกด้วยฉากเติมแรงและหมึกชุดเดียวกัน จากนั้นเลือก solver ของแต่ละไฟล์ที่เฟรม 31 ตรวจจากข้อมูลใน capture แล้วว่า simulation buffer และค่าที่ส่งให้สอง pass แรกของเฟรมตรงกันทุกไบต์ ทั้งสองไฟล์ replay ผ่านใน RenderDoc 1.47

ใน Event Browser ให้เปิด `Jacobi: Pressure iterations` เพื่อดู dispatch ทั้ง 640 รอบ หรือไล่ดู pass ที่ขึ้นต้นด้วย `WoB:` ตั้งแต่การคำนวณที่ผนัง การรวมผลจากเส้นทาง ไปจนถึงการแก้ความเร็วบนหน้าเซลล์

## เวลา GPU · median / p95 หน่วย ms

วัดบน AMD Radeon RX 6600M ที่ framebuffer 1920×1080, timestep 1/60 s และ IMMEDIATE presentation ใช้ Release และวัดแยกจากการจับภาพโดยปิด RenderDoc กับ validation แต่ละ solver รันฉากเดียวกันต่อเนื่อง โดย warmup 30 เฟรมและบันทึกอีก 300 เฟรม

| รวม | Jacobi | Walk-on-boundary |
| --- | ---: | ---: |
| Projection | 0.97454 / 1.31978 | 1.04276 / 1.04976 |
| ทั้งเฟรมบน GPU | 1.08024 / 1.42986 | 1.14934 / 1.15996 |

| Pass ที่ใช้ร่วมกัน | Jacobi | Walk-on-boundary |
| --- | ---: | ---: |
| Inject ink and force | 0.00436 / 0.00472 | 0.00440 / 0.00524 |
| Advect velocity | 0.00240 / 0.00244 | 0.00240 / 0.00244 |
| Advect dye | 0.00212 / 0.00220 | 0.00212 / 0.00236 |
| Render dye | 0.04680 / 0.04756 | 0.04658 / 0.04756 |
| Copy to swapchain | 0.05024 / 0.05624 | 0.05028 / 0.05680 |

| Projection ของ Jacobi | GPU ms |
| --- | ---: |
| Divergence | 0.00140 / 0.00144 |
| Pressure iterations รวม 640 dispatches | 0.97164 / 1.31666 |
| Subtract gradient | 0.00148 / 0.00152 |

| Projection ของ walk-on-boundary | GPU ms |
| --- | ---: |
| Copy velocity in | 0.00104 / 0.00116 |
| Divergence check | 0.02016 / 0.02068 |
| Prepare samples | 0.00128 / 0.00152 |
| Wall volume | 0.08872 / 0.09112 |
| Trace and scatter | 0.04204 / 0.04416 |
| Reduce wall bins | 0.06332 / 0.06460 |
| MAC face projection | 0.82532 / 0.83040 |
| Copy velocity out | 0.00120 / 0.00320 |

Walk-on-boundary ใช้ 16,384 เส้นทาง เส้นละ 4 ครั้ง และ 1,024 คู่ตัวอย่างต่อ volume integral เวลาทั้งเฟรมจบหลังคัดลอกภาพและเปลี่ยน layout ของ swapchain ก่อน present ค่า projection และทั้งเฟรมคำนวณจากเวลารวมของแต่ละเฟรมก่อนหา median และ p95
