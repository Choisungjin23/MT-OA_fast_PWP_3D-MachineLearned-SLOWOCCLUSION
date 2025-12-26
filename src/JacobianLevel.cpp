#include "../include/JacobianLevel.hpp"

JacobianLevel::JacobianLevel(int level_num)
{
    level_number = level_num ;
    flag_new_frame = true ;
    if(level_num == 0)
    {
        width = LEVEL0_WIDTH ;
        height = LEVEL0_HEIGHT ;
    }
    else if(level_num == 1)
    {
        width = LEVEL1_WIDTH ;
        height = LEVEL1_HEIGHT ;
    }
    else if(level_num == 2)
    {
        width = LEVEL2_WIDTH ;
        height = LEVEL2_HEIGHT ;
    }
    
    j0= nullptr ;
    j1= nullptr ;
    j2= nullptr ;
    j3= nullptr ;
    j4= nullptr ;
    j5= nullptr ;
    h00= nullptr ;
    h01= nullptr ;
    h02= nullptr ;
    h03= nullptr ;
    h04= nullptr ;
    h05= nullptr ;
    h11= nullptr ;
    h12= nullptr ;
    h13= nullptr ;
    h14= nullptr ;
    h15= nullptr ;
    h22= nullptr ;
    h23= nullptr ;
    h24= nullptr ;
    h25= nullptr ;
    h33= nullptr ;
    h34= nullptr ;
    h35= nullptr ;
    h44= nullptr ;
    h45= nullptr ;
    h55= nullptr ;
}

void JacobianLevel::SetUpClassMember()
{
    init_device_memory(j0, width * height * sizeof(float));
    init_device_memory(j1, width * height * sizeof(float));
    init_device_memory(j2, width * height * sizeof(float));
    init_device_memory(j3, width * height * sizeof(float));
    init_device_memory(j4, width * height * sizeof(float));
    init_device_memory(j5, width * height * sizeof(float));
    init_device_memory(h00, width * height * sizeof(float));
    init_device_memory(h01, width * height * sizeof(float));
    init_device_memory(h02, width * height * sizeof(float));
    init_device_memory(h03, width * height * sizeof(float));
    init_device_memory(h04, width * height * sizeof(float));
    init_device_memory(h05, width * height * sizeof(float));
    init_device_memory(h11, width * height * sizeof(float));
    init_device_memory(h12, width * height * sizeof(float));
    init_device_memory(h13, width * height * sizeof(float));
    init_device_memory(h14, width * height * sizeof(float));
    init_device_memory(h15, width * height * sizeof(float));
    init_device_memory(h22, width * height * sizeof(float));
    init_device_memory(h23, width * height * sizeof(float));
    init_device_memory(h24, width * height * sizeof(float));
    init_device_memory(h25, width * height * sizeof(float));
    init_device_memory(h33, width * height * sizeof(float));
    init_device_memory(h34, width * height * sizeof(float));
    init_device_memory(h35, width * height * sizeof(float));
    init_device_memory(h44, width * height * sizeof(float));
    init_device_memory(h45, width * height * sizeof(float));
    init_device_memory(h55, width * height * sizeof(float));
}

void JacobianLevel::CleanUpMemory()
{
    free_device_memory(j0);
    free_device_memory(j1);
    free_device_memory(j2);
    free_device_memory(j3);
    free_device_memory(j4);
    free_device_memory(j5);
    free_device_memory(h00);
    free_device_memory(h01);
    free_device_memory(h02);
    free_device_memory(h03);
    free_device_memory(h04);
    free_device_memory(h05);
    free_device_memory(h11);
    free_device_memory(h12);
    free_device_memory(h13);
    free_device_memory(h14);
    free_device_memory(h15);
    free_device_memory(h22);
    free_device_memory(h23);
    free_device_memory(h24);
    free_device_memory(h25);
    free_device_memory(h33);
    free_device_memory(h34);
    free_device_memory(h35);
    free_device_memory(h44);
    free_device_memory(h45);
    free_device_memory(h55);
}
