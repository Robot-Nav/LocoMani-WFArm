"""Synchronize externally supplied commands without appending a second frame."""


def sync_command_history(observation,histories,commands,initialize=False):
    definitions=[('velocity_commands',219,3),('pose_commands',228,7),('gripper_commands',249,1)]
    if 'actions' in commands:definitions.append(('actions',150,23))
    for name,start,width in definitions:
        value=commands[name];history=histories[name]
        if history._buffer is None or history._pointer<0:raise RuntimeError('Command history is not initialized')
        if initialize:
            history._buffer[:]=value
            for frame in range(3):observation[:,start+frame*width:start+(frame+1)*width]=value
        else:
            history._buffer[history._pointer]=value
            observation[:,start+2*width:start+3*width]=value
