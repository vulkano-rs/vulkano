// This example demonstrates using the `VK_KHR_multiview` extension to render to multiple layers of
// the framebuffer in one render pass. This can significantly improve performance in cases where
// multiple perspectives or cameras are very similar like in virtual reality or other types of
// stereoscopic rendering where the left and right eye only differ in a small position offset.

use std::{fs::File, io::BufWriter, path::Path, slice, sync::Arc};
use vulkano::{
    buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage},
    device::{
        physical::PhysicalDeviceType, Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures,
        Queue, QueueCreateInfo, QueueFlags,
    },
    format::Format,
    image::{Image, ImageAspects, ImageCreateInfo, ImageSubresourceLayers, ImageType, ImageUsage},
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo, InstanceExtensions},
    memory::allocator::{AllocationCreateInfo, DeviceLayout, MemoryTypeFilter},
    pipeline::{
        graphics::{
            color_blend::{ColorBlendAttachmentState, ColorBlendState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::RasterizationState,
            vertex_input::{Vertex, VertexDefinition},
            viewport::{Viewport, ViewportState},
            GraphicsPipelineCreateInfo,
        },
        GraphicsPipeline, PipelineLayout, PipelineShaderStageCreateInfo,
    },
    render_pass::Subpass,
    DeviceSize, VulkanLibrary,
};
use vulkano_taskgraph::{
    command_buffer::{BufferImageCopy, CopyImageToBufferInfo, RecordingCommandBuffer},
    graph::{AttachmentInfo, CompileInfo, ExecutableTaskGraph, FramebufferInfo, TaskGraph},
    resource::{AccessTypes, Flight, HostAccessType, ImageLayoutType, Resources},
    resource_map, ClearValues, Id, QueueFamilyType, Task, TaskContext, TaskResult,
};

fn main() {
    let app = App::new();
    app.redraw();
}

struct App {
    device: Arc<Device>,
    queue: Arc<Queue>,
    resources: Arc<Resources>,
    flight_id: Id<Flight>,
    image_id: Id<Image>,
    buffer_id: Id<Buffer>,
    rcx: Option<RenderContext>,
}

struct RenderContext {
    task_graph: ExecutableTaskGraph<RenderContext>,
}

impl App {
    fn new() -> Self {
        let library = unsafe { VulkanLibrary::new() }.unwrap();
        let instance = Instance::new(
            &library,
            &InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                enabled_extensions: &InstanceExtensions {
                    // Required to get multiview limits.
                    khr_get_physical_device_properties2: true,
                    ..InstanceExtensions::empty()
                },
                ..Default::default()
            },
        )
        .unwrap();

        let device_extensions = DeviceExtensions {
            ..DeviceExtensions::empty()
        };
        let device_features = DeviceFeatures {
            // enabling the `multiview` feature will use the `VK_KHR_multiview` extension on Vulkan
            // 1.0 and the device feature on Vulkan 1.1+.
            multiview: true,
            ..DeviceFeatures::empty()
        };
        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .filter(|p| {
                p.supported_extensions().contains(&device_extensions)
                    && p.supported_features().contains(&device_features)
            })
            .filter(|p| {
                // This example renders to two layers of the framebuffer using the multiview
                // extension, so we check that at least two views are supported by the device. Not
                // checking this on a device that doesn't support two views will lead to a runtime
                // error when creating the `RenderPass`. The `max_multiview_view_count` field will
                // be `None` when the `VK_KHR_get_physical_device_properties2` instance extension
                // hasn't been enabled.
                p.properties().max_multiview_view_count.unwrap_or(0) >= 2
            })
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .position(|q| q.queue_flags.intersects(QueueFlags::GRAPHICS))
                    .map(|i| (p, i as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                PhysicalDeviceType::Other => 4,
                _ => 5,
            })
            // A real application should probably fall back to rendering the framebuffer layers in
            // multiple passes when multiview isn't supported.
            .expect(
                "no device supports two multiview views or the \
                `VK_KHR_get_physical_device_properties2` instance extension has not been loaded",
            );

        println!(
            "Using device: {} (type: {:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type,
        );

        let (device, queues) = Device::new(
            &physical_device,
            &DeviceCreateInfo {
                queue_create_infos: &[QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                enabled_extensions: &device_extensions,
                enabled_features: &device_features,
                ..Default::default()
            },
        )
        .unwrap();

        let [queue] = queues.try_into().unwrap();

        let resources = Resources::new(&device, &Default::default()).unwrap();

        let flight_id = resources.create_flight(2).unwrap();

        let image_extent = [512, 512, 1];
        let image_id = resources
            .create_image(
                &ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::R8G8B8A8_UNORM,
                    extent: image_extent,
                    array_layers: 2,
                    usage: ImageUsage::TRANSFER_SRC | ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                &AllocationCreateInfo::default(),
            )
            .unwrap();

        let buffer_id = resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_DST,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                    ..Default::default()
                },
                DeviceLayout::new_unsized::<[u8]>(
                    DeviceSize::from(image_extent[0]) * DeviceSize::from(image_extent[1]) * 4 * 2,
                )
                .unwrap(),
            )
            .unwrap();

        let mut app = App {
            device,
            queue,
            resources,
            flight_id,
            image_id,
            buffer_id,
            rcx: None,
        };

        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: [image_extent[0] as f32, image_extent[1] as f32],
            min_depth: 0.0,
            max_depth: 1.0,
        };

        let mut task_graph = TaskGraph::new(&app.resources);

        let framebuffer_id = task_graph.add_framebuffer(&FramebufferInfo {
            layer_count: 2,
            // FIXME:
            // // The correlated view masks indicate sets of views that may be more efficient to
            // // render concurrently.
            // correlated_view_masks: &[0b11],
            ..Default::default()
        });

        let scene_node_id = task_graph
            .create_task_node(
                "Scene",
                QueueFamilyType::Graphics,
                SceneTask::new(&app, image_id),
            )
            .framebuffer(framebuffer_id)
            .color_attachment(
                image_id,
                AccessTypes::COLOR_ATTACHMENT_READ | AccessTypes::COLOR_ATTACHMENT_WRITE,
                ImageLayoutType::Optimal,
                &AttachmentInfo {
                    clear: true,
                    ..Default::default()
                },
            )
            // The view mask indicates which layers of the framebuffer the task node should render.
            .view_mask(0b11)
            .build();

        let readback_node_id = task_graph
            .create_task_node(
                "Readback",
                QueueFamilyType::Graphics,
                ReadbackTask::new(image_id, buffer_id),
            )
            .image_access(
                image_id,
                AccessTypes::COPY_TRANSFER_READ,
                ImageLayoutType::Optimal,
            )
            .buffer_access(buffer_id, AccessTypes::COPY_TRANSFER_WRITE)
            .build();

        task_graph
            .add_edge(scene_node_id, readback_node_id)
            .unwrap();

        let mut task_graph = unsafe {
            task_graph.compile(&CompileInfo {
                queues: &[&app.queue],
                flight_id,
                ..Default::default()
            })
        }
        .unwrap();

        let scene_node = task_graph.task_node_mut(scene_node_id).unwrap();
        let subpass = scene_node.subpass().unwrap().clone();
        scene_node
            .task_mut()
            .downcast_mut::<SceneTask>()
            .unwrap()
            .create_pipeline(&app, &viewport, &subpass);

        app.rcx = Some(RenderContext { task_graph });

        app
    }

    fn redraw(&self) {
        let rcx = self.rcx.as_ref().unwrap();

        let resource_map = resource_map!(&rcx.task_graph).unwrap();

        match unsafe { rcx.task_graph.execute(resource_map, rcx, || {}) } {
            Ok(()) => {}
            Err(e) => {
                panic!("failed to execute next frame: {e:?}");
            }
        }

        let flight = self.resources.flight(self.flight_id);
        flight.wait_idle().unwrap();

        let image_state = self.resources.image(self.image_id);
        let [width, height, _] = image_state.image().extent();

        unsafe {
            vulkano_taskgraph::execute(
                &self.queue,
                &self.resources,
                self.flight_id,
                |_cbf, tcx| {
                    let buffer_content = tcx.read_buffer::<[u8]>(self.buffer_id, ..);
                    let image_size = width as usize * height as usize * 4;
                    let (buffer1_content, buffer2_content) = buffer_content.split_at(image_size);

                    // Write each layer to its own file.
                    write_image_buffer_to_file(buffer1_content, width, height, "multiview1.png");
                    write_image_buffer_to_file(buffer2_content, width, height, "multiview2.png");

                    Ok(())
                },
                [(self.buffer_id, HostAccessType::Read)],
                [],
                [],
            )
        }
        .unwrap();
    }
}

#[derive(Clone, Copy, BufferContents, Vertex)]
#[repr(C)]
struct MyVertex {
    #[format(R32G32_SFLOAT)]
    position: [f32; 2],
}

struct SceneTask {
    pipeline: Option<Arc<GraphicsPipeline>>,
    vertex_buffer_id: Id<Buffer>,
    image_id: Id<Image>,
}

impl SceneTask {
    fn new(app: &App, image_id: Id<Image>) -> Self {
        let vertices = [
            MyVertex {
                position: [-0.5, -0.25],
            },
            MyVertex {
                position: [0.0, 0.5],
            },
            MyVertex {
                position: [0.25, -0.1],
            },
        ];
        let vertex_buffer_id = app
            .resources
            .create_buffer(
                &BufferCreateInfo {
                    usage: BufferUsage::VERTEX_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                DeviceLayout::for_value(vertices.as_slice()).unwrap(),
            )
            .unwrap();

        unsafe {
            vulkano_taskgraph::execute(
                &app.queue,
                &app.resources,
                app.flight_id,
                |_cbf, tcx| {
                    tcx.write_buffer::<[MyVertex]>(vertex_buffer_id, ..)
                        .copy_from_slice(&vertices);

                    Ok(())
                },
                [(vertex_buffer_id, HostAccessType::Write)],
                [],
                [],
            )
        }
        .unwrap();

        SceneTask {
            pipeline: None,
            vertex_buffer_id,
            image_id,
        }
    }

    fn create_pipeline(&mut self, app: &App, viewport: &Viewport, subpass: &Subpass) {
        let pipeline = {
            let vs = unsafe { vs::load(&app.device) }
                .unwrap()
                .entry_point("main")
                .unwrap();
            let fs = unsafe { fs::load(&app.device) }
                .unwrap()
                .entry_point("main")
                .unwrap();
            let vertex_input_state = MyVertex::per_vertex().definition(&vs).unwrap();
            let stages = [
                PipelineShaderStageCreateInfo::new(&vs),
                PipelineShaderStageCreateInfo::new(&fs),
            ];
            let layout = PipelineLayout::from_stages(&app.device, &stages).unwrap();

            GraphicsPipeline::new(
                &app.device,
                None,
                &GraphicsPipelineCreateInfo {
                    stages: &stages,
                    vertex_input_state: Some(&vertex_input_state),
                    input_assembly_state: Some(&InputAssemblyState::default()),
                    viewport_state: Some(&ViewportState {
                        viewports: slice::from_ref(viewport),
                        ..Default::default()
                    }),
                    rasterization_state: Some(&RasterizationState::default()),
                    multisample_state: Some(&MultisampleState::default()),
                    color_blend_state: Some(&ColorBlendState {
                        attachments: &[ColorBlendAttachmentState::default()],
                        ..Default::default()
                    }),
                    subpass: Some(subpass.into()),
                    ..GraphicsPipelineCreateInfo::new(&layout)
                },
            )
            .unwrap()
        };

        self.pipeline = Some(pipeline);
    }
}

impl Task for SceneTask {
    type World = RenderContext;

    fn clear_values(&self, clear_values: &mut ClearValues<'_>, _rcx: &Self::World) {
        clear_values.set(self.image_id, [2.0 / 255.0, 6.0 / 255.0, 24.0 / 255.0, 1.0]);
    }

    unsafe fn execute(
        &self,
        cbf: &mut RecordingCommandBuffer<'_>,
        _tcx: &mut TaskContext<'_>,
        _rcx: &Self::World,
    ) -> TaskResult {
        cbf.bind_pipeline(self.pipeline.as_ref().unwrap());
        cbf.bind_vertex_buffers(0, &[self.vertex_buffer_id], &[0], &[], &[]);

        // Drawing commands are broadcast to each view in the view mask of the active renderpass,
        // which means only a single draw call is needed to draw to multiple layers of the
        // framebuffer.
        unsafe { cbf.draw(3, 1, 0, 0) };

        Ok(())
    }
}

struct ReadbackTask {
    image_id: Id<Image>,
    buffer_id: Id<Buffer>,
}

impl ReadbackTask {
    fn new(image_id: Id<Image>, buffer_id: Id<Buffer>) -> Self {
        ReadbackTask {
            image_id,
            buffer_id,
        }
    }
}

impl Task for ReadbackTask {
    type World = RenderContext;

    unsafe fn execute(
        &self,
        cbf: &mut RecordingCommandBuffer<'_>,
        tcx: &mut TaskContext<'_>,
        _rcx: &Self::World,
    ) -> TaskResult {
        let image_state = tcx.image(self.image_id);
        let image_extent = image_state.image().extent();

        // Copy the image layers to different buffers to save them as individual images to disk.
        cbf.copy_image_to_buffer(&CopyImageToBufferInfo {
            src_image: self.image_id,
            dst_buffer: self.buffer_id,
            regions: &[BufferImageCopy {
                image_subresource: ImageSubresourceLayers {
                    aspects: ImageAspects::COLOR,
                    ..Default::default()
                },
                image_extent,
                ..Default::default()
            }],
            ..Default::default()
        });

        Ok(())
    }
}

// Note the `#extension GL_EXT_multiview : enable`, which enables the multiview extension for the
// shader, and the use of `gl_ViewIndex`, which contains a value based on which view the shader is
// being invoked for. In this example, `gl_ViewIndex` is used to toggle a hardcoded offset for
// vertex positions, but in a VR application, you could easily use it as an index to a uniform
// array that contains the transformation matrices for the left and right eye.
mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        src: r"
            #version 450
            #extension GL_EXT_multiview : enable

            layout(location = 0) in vec2 position;

            void main() {
                gl_Position = vec4(position, 0.0, 1.0) + gl_ViewIndex * vec4(0.25, 0.25, 0.0, 0.0);
            }
        ",
    }
}

mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r"
            #version 450

            layout(location = 0) out vec4 f_color;

            void main() {
                f_color = vec4(251.0 / 255.0, 113.0 / 255.0, 133.0 / 255.0, 1.0);
            }
        ",
    }
}

fn write_image_buffer_to_file(buffer_content: &[u8], width: u32, height: u32, file_name: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file_name);
    let file = File::create(&path).unwrap();
    let writer = &mut BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(buffer_content).unwrap();

    if let Ok(path) = path.canonicalize() {
        println!("Saved to {}", path.display());
    }
}
