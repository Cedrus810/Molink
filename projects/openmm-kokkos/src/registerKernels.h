#ifndef OPENMM_MOLINK_REGISTERKERNELS_H_
#define OPENMM_MOLINK_REGISTERKERNELS_H_

/* 显式注册入口: 测试与应用直接链接插件库时调用;
 * 插件 .so 的 extern "C" 入口(registerReference.cpp / registerCuda.cpp)调用同名函数。
 */

namespace OpenMM {

// 为 Reference 平台注册 CalcMOLINKForce kernel 工厂。
void registerMolinkReferenceKernels();

// 为 CUDA 平台注册 CalcMOLINKForce kernel 工厂。
void registerMolinkCudaKernels();

} // namespace OpenMM

#endif /*OPENMM_MOLINK_REGISTERKERNELS_H_*/
