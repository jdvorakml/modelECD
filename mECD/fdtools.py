import os


def create_dir_if_not_exist(dirname, path='absolute'):

    if not os.path.exists(dirname):
        os.mkdir(dirname)
        print('Creating directory "{}"...' .format(dirname))
    else:
        print('Directory "{}" already exists.'.format(dirname))
      
    if path == 'absolute':
        return os.path.abspath(dirname)
    elif path == 'relative':
        return dirname
    else:
        print('create_dir_if_not_exist: Uknown path option!')


def create_new_dir(dirname, path='absolute'):

    if not os.path.exists(dirname):
        os.mkdir(dirname)
        print('Creating directory "{}"...'.format(dirname))
        if path == 'absolute':
            return os.path.abspath(dirname)
        elif path == 'relative':
            return dirname
        else:
            print('create_new_dir: Uknown path option!')

    else:
        i = 1
        while True:
            i += 1
            new_dirname = dirname + '_' + str(i)
            if os.path.exists(new_dirname):
                continue
            else:
                os.mkdir(new_dirname)
                print('Directory "{}" already exists.'.format(dirname))
                print('Creating instead directory "{}"...'.format(new_dirname))
                if path == 'absolute':
                    return os.path.abspath(new_dirname)
                elif path == 'relative':
                    return new_dirname
                else:
                    print('create_new_dir: Uknown path option!')
