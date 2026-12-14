// Experimental fixed-shape Q8 vocabulary projection for SmolLM2-135M.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLBuffer> weights, input, output;
int gpu_start(const void *data) {
  @autoreleasepool {
    device = MTLCreateSystemDefaultDevice();
    if (!device)
      return 0;
    queue = [device newCommandQueue];
    NSString *code =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void head(device const char *w [[buffer(0)]], device const "
         "char *x [[buffer(1)]], device int *y [[buffer(2)]],uint r "
         "[[threadgroup_position_in_grid]],uint lane "
         "[[thread_index_in_threadgroup]]){"
         "int v=0; for(uint i=lane*4;i<576;i+=128) {for(uint j=0;j<4;j++) "
         "v+=int(x[i+j])*int(w[580*r+4+i+j]);}"
         "int t=simd_sum(v); if(lane==0)y[r]=t;}";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:code
                                              options:nil
                                                error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 0;
    }
    pipeline = [device
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"head"]
                                      error:&err];
    if (!pipeline || pipeline.threadExecutionWidth != 32)
      return 0;
    weights = [device newBufferWithBytes:data
                                  length:49152 * 580
                                 options:MTLResourceStorageModeShared];
    input = [device newBufferWithLength:576
                                options:MTLResourceStorageModeShared];
    output = [device newBufferWithLength:49152 * 4
                                 options:MTLResourceStorageModeShared];
    return queue && weights && input && output;
  }
}
int gpu_head(const int8_t *x, int *y) {
  @autoreleasepool {
    memcpy(input.contents, x, 576);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc)
      return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:weights offset:0 atIndex:0];
    [enc setBuffer:input offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(49152, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      return 0;
    memcpy(y, output.contents, 49152 * 4);
    return 1;
  }
}
